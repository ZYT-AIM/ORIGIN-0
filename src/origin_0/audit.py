"""Optional evidence for a single serial RoboTwin WS session. Never drives inference."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import weakref


def _warn(reason):
    try:
        print(f"ORIGIN_0 audit INVALID: {reason}", file=sys.stderr, flush=True)
    except Exception:
        pass  # A closed diagnostic stream must not break the policy either.


def _open_events(directory):
    path = Path(directory)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("Expected a private absolute directory")
    # Pin every ancestor while descending. Never resolve a link or reopen by name.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = None
        for part in path.parts:
            parent = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("Expected an owner-only directory")
        with os.scandir(parent) as entries:
            if next(entries, None) is not None:
                raise FileExistsError("Expected an empty directory")
        fd = os.open("events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=parent)
        try:
            os.fchmod(fd, 0o600)
            return os.fdopen(fd, "wb", buffering=0)
        except Exception:
            os.close(fd)
            raise


def start_audit(model):
    try:
        directory = os.environ.get("ORIGIN_0_AUDIT_DIR")
        if directory:
            audit = CaseAudit(directory, model.model_cfg)
            weakref.finalize(model, audit.close)
            return audit
    except Exception as exc:
        _warn(f"open failed ({type(exc).__name__})")
    return None


class CaseAudit:
    def __init__(self, directory, config):
        self.task = config.get("task_name")
        self.text_mode = config.get("text_mode", "online")
        self.conditioning = None
        self.case_id = self.trial_id = None
        self.seq = self.attempt = 0
        self.phase = "idle"
        self.seeds = set()
        self.prepared = None
        self.reset_seq = None
        self.valid = True
        self.failed = False
        self.stream = _open_events(directory)
        if config.get("eval_batch"):
            self.record("unsupported_batch")

    def close(self):
        if self.phase != "idle" or not self.seq:
            self.valid = False
            _warn("incomplete session")
        try:
            self.stream.close()
        except Exception:
            _warn("close failed")

    def record(self, event, *args):
        try:
            if self.failed:
                return
            if event == "conditioning":
                self._conditioning(*args)
                return
            if event == "observation":
                _, indices, episodes, batch = args
                if batch or indices != [0] or len(episodes) != 1:
                    event = "unsupported_batch_or_env"
                else:
                    event = "first_obs"
            fields, errors = self._transition(event, *args)
            if fields is None:
                return
            self.seq += 1
            if errors:
                self.valid = False
                _warn(f"event {self.seq} {event} {','.join(errors)}")
            row = dict(seq=self.seq, event=event, attempt=self.attempt if self.prepared else None,
                       reset_seq=self.reset_seq,
                       valid=self.valid, errors=errors, **fields)
            if event == "trial_end":
                self.prepared = self.reset_seq = None
            data = (json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
            if self.stream.write(data) != len(data):
                raise OSError("Short audit write")
            os.fsync(self.stream.fileno())
        except Exception as exc:
            self.failed = True
            self.valid = False
            _warn(f"{event} failed ({type(exc).__name__}), recording stopped")
            try:
                self.stream.close()
            except Exception:
                pass

    def _conditioning(self, instruction, source, tensors):
        import torch
        from .conditioning import text_key

        if self.phase != "observed" or self.prepared is None or instruction != self.prepared[2]:
            raise ValueError("Unmatched instruction")
        context, mask = tensors
        digest = hashlib.sha256(context.contiguous().view(torch.uint8).numpy().tobytes())
        digest.update(mask.contiguous().numpy().tobytes())
        evidence = dict(mode=self.text_mode, source=source, key=text_key(instruction),
                        policy_sha256=digest.hexdigest())
        if self.conditioning is not None and evidence != self.conditioning:
            raise ValueError("Conditioning changed during trial")
        self.conditioning = evidence

    def _transition(self, event, *args):
        errors = []
        if event == "prepare_case":
            if self.phase != "idle":
                errors.append("duplicate_prepare" if self.phase == "prepared" else "missing_trial_end")
            self.conditioning = None
            self.attempt += 1
            self.reset_seq = None
            self.phase = "prepared"
            meta = args[0] if isinstance(args[0], dict) else {}
            task, seed = meta.get("task_name"), meta.get("seed")
            case_id, text = meta.get("action_case_id"), meta.get("instruction")
            if not isinstance(task, str) or not task.strip() or meta.get("action_type") != "ee":
                errors.append("invalid_case")
            if self.task is None:
                self.task = task
            if self.attempt == 1:
                self.case_id = case_id
            if task != self.task or case_id != self.case_id:
                errors.append("mixed_case")
            if type(seed) is not int:
                errors.append("missing_or_invalid_seed")
            elif seed in self.seeds:
                errors.append("duplicate_seed")
            else:
                self.seeds.add(seed)
            if not isinstance(text, str) or not text.strip():
                errors.append("missing_instruction")
            self.prepared = (task, seed, text)
            return dict(task_name=task, seed=seed, instruction=text,
                        action_type=meta.get("action_type"), action_case_id=case_id), errors

        if event == "reset":
            if self.phase != "prepared":
                errors.append("missing_prepare" if self.phase == "idle" else "duplicate_reset")
            self.phase = "reset"
            self.reset_seq = self.seq + 1
            episodes, order = args
            if episodes or order:
                errors.append("uncleared_state")
            return dict(episode_count=len(episodes), order=list(order)), errors

        if event == "first_obs":
            observations, indices, episodes, _ = args
            episode = episodes[0]
            if self.phase == "observed" and episode.step > 0:
                return None, []
            if self.phase != "reset":
                errors.append("duplicate_first" if self.phase == "observed" else "missing_reset")
            self.phase = "observed"
            text = observations[0].get("instruction")
            matches = (self.prepared is not None and isinstance(text, str)
                       and text == self.prepared[2] == episode.instruction)
            if not matches:
                errors.append("instruction_mismatch")
            history = [frame.step for frame in episode.frames]
            if episode.step != 0 or history != [0]:
                errors.append("invalid_initial_state")
            return dict(env_idx=indices[0], local_step=episode.step, history_steps=history,
                        instruction=text, instruction_match=matches), errors

        if event == "trial_end":
            result = args[0] if isinstance(args[0], dict) else {}
            task, seed = result.get("task_name"), result.get("seed")
            success, trial_id = result.get("success"), result.get("trial_id")
            if self.phase == "idle":
                errors.append("unexpected_end")
            elif self.phase == "prepared":
                errors.append("missing_reset")
            if self.phase != "observed":
                errors.append("missing_first_obs")
            if self.attempt == 1:
                self.trial_id = trial_id
            if (self.prepared is None or (task, seed) != self.prepared[:2]
                    or type(seed) is not int or type(success) is not bool or trial_id != self.trial_id):
                errors.append("end_mismatch")
            self.phase = "idle"
            fields = dict(task_name=task, seed=seed, success=success, trial_id=trial_id)
            if self.text_mode != "cache":
                fields["conditioning"] = self.conditioning
                if self.conditioning is None:
                    errors.append("missing_conditioning")
            return fields, errors

        if event == "unsupported_batch_or_env":
            return dict(env_indices=args[1]), [event]
        return {}, ["unsupported_batch"]
