from typing import NamedTuple

class _ValidationView(NamedTuple):
    robot_action_dim_info: dict
    action_type: str | None


def _validation_view(env):
    dims = getattr(env, "robot_action_dim_info", None)
    if dims is None:
        return env
    action_type = getattr(env, "action_type", None) or getattr(env, "deploy_cfg", {}).get("action_type")
    if not action_type:
        for field in getattr(env, "additional_info", "").split(","):
            if field.startswith("action_type="):
                action_type = field.removeprefix("action_type=")
                break
    return _ValidationView(dims, action_type)


def _robodojo(task_env):
    deploy_cfg = getattr(task_env, "deploy_cfg", None) or {}
    if isinstance(deploy_cfg, dict) and deploy_cfg.get("bench_name") == "RoboDojo":
        return True
    if getattr(task_env, "bench_name", None) == "RoboDojo":
        return True
    return "bench_name=RoboDojo" in str(getattr(task_env, "additional_info", "") or "")


def _eval_one_episode_sparse(task_env, model_client):
    from XPolicyLab.utils.action_chunks import validate_action_chunk

    model_client.call(func_name="reset")
    view = _validation_view(task_env)
    while not task_env.is_episode_end():
        model_client.call(func_name="update_obs", obs=task_env.get_obs())
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, view)
        for step, action in enumerate(actions):
            task_env.take_action(action)
            if task_env.is_episode_end():
                return
            if step + 1 < len(actions):
                task_env.get_obs()


def _eval_one_episode_batch_sparse(task_env, model_client):
    from XPolicyLab.utils.action_chunks import validate_action_batch

    model_client.call(func_name="reset")
    view = _validation_view(task_env)
    while not task_env.is_episode_end():
        indices = task_env.get_running_env_idx_list()
        if not indices:
            break
        model_client.call(func_name="update_obs_batch", obs=task_env.get_obs_batch(indices))
        chunks = model_client.call(func_name="get_action_batch", obs=indices)
        horizon = validate_action_batch(chunks, len(indices), view)
        by_env = dict(zip(indices, chunks))
        for step in range(horizon):
            task_env.take_action_batch([by_env[idx][step] for idx in indices], indices)
            if task_env.is_episode_end():
                return
            indices = task_env.get_running_env_idx_list()
            if not indices:
                return
            if step + 1 < horizon:
                task_env.get_obs_batch(indices)


def eval_one_episode(TASK_ENV, model_client):
    if _robodojo(TASK_ENV):
        return _eval_one_episode_sparse(TASK_ENV, model_client)

    libero = (getattr(TASK_ENV, "bench_name", "LIBERO-Plus") == "LIBERO-Plus"
              and getattr(TASK_ENV, "action_type", None) == "eef"
              and getattr(TASK_ENV, "control_freq", None) == 20)
    if not libero:
        from XPolicyLab.utils.action_chunks import validate_action_chunk

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        if not libero:
            validate_action_chunk(actions, TASK_ENV)

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)

def eval_one_episode_batch(TASK_ENV, model_client):
    from XPolicyLab.utils.action_chunks import validate_action_batch

    if _robodojo(TASK_ENV):
        return _eval_one_episode_batch_sparse(TASK_ENV, model_client)

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = validate_action_batch(actions, len(env_idx_list), TASK_ENV)
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]

            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
