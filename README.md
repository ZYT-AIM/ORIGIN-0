<div align="center">

<h1>ORIGIN-0: Embracing Action-Centric<br>Physical AI Pretraining</h1>

<hr>

<b>Technical Report · December 2026</b>

<p>
  <a href="https://arxiv.org/abs/2612.40796"><img src="https://img.shields.io/badge/arXiv-2612.40796-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://zyt-aim.github.io/ORIGIN-0/"><img src="https://img.shields.io/badge/Project-Page-2F6FDE?style=flat&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="#inference-assets"><img src="https://img.shields.io/badge/Code-ORIGIN__0-2F6FDE?style=flat&logo=github&logoColor=white" alt="ORIGIN_0 inference"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-2E8B57?style=flat" alt="Citation BibTeX"></a>
</p>

<p><b>ZYT AI Team</b></p>

</div>

ORIGIN-0 is one 1B model for driving, navigation and manipulation. It is pretrained from scratch, in a single stage, without distillation, and uses no pretrained ViT, VLM or video model.

## Highlights

- **One objective.** RAW Learning predicts the next latent state and the latent action, and decodes only the physical action. It never reconstructs a pixel. Representation learning, world modeling and policy pretraining become three self-supervised losses in one latent space, and the model can learn from action-free video.
- **One backbone.** The World Transformer is ViT-free. 3D viewing rays (Plücker) and physical-time encodings place every input in one 4D space-time frame, so it reads any camera rig at any frame rate. 512 latent tokens summarize any input, and a generalist action interface drives any embodiment.
- **One model for cars and robots.** A single pretrained model transfers to open- and closed-loop driving, bimanual manipulation and real robots. It is trained on ~28,000 h of driving, navigation and manipulation data.

## Results

The same ORIGIN-0 checkpoint is fine-tuned or evaluated directly on each benchmark.

| Benchmark | Setting | Result |
|---|---|---|
| Waymo WOD-E2E | Open-loop planning, test set | RFS **8.22** (Spotlight 7.50) |
| NVIDIA AlpaSim | Closed-loop driving, zero-shot | Score **85.2** after fine-tuning the action decoder only; 80.5 straight from pretraining |
| RoboTwin 2.0 | Bimanual, 50 tasks, trained on clean demos only | Avg SR **77.28%** (Clean 85.04% / Random 69.52%), 1.3B params |
| LIBERO-Plus | Zero-shot robustness, 10,030 perturbed tasks | SR **78.1%** |
| RoboDojo | 42 tasks, 5 capability dimensions | SR **23.72%**, score 28.84, Memory 48.44% |

Real-robot deployment, zero-shot on AgileX PiPER (wrist fisheye camera as the only input, no data from this platform) and navigation on Unitree Go2-W (all compute on board, one RTX 5090).

## Method in brief

ORIGIN-0 encodes the observation history into a latent state `s_t`. An inverse dynamics encoder infers a compact latent action `a_t` from `(s_t, s_{t+1})`. A variational bound gives three equally weighted terms:

```
L_RAW = L_action (decode u_t) + L_dynamics (predict s_{t+1}) + L_policy (predict a_t)
```

A stop-gradient on the two latent targets prevents representation collapse, with no EMA target network or extra regularizer.

Five Transformer modules share one block design (width 1024, 12 layers each) and communicate only through the state latent (512 tokens) and the action latent (32 tokens):

| Module | Output | Params | Used at inference |
|---|---|---|---|
| World Transformer | 512 × 1024 | 270M | Always |
| Inverse Dynamics Encoder | 32 × 1024 | 200M | Training only |
| Forward Dynamics Predictor | 512 × 1024 | 210M | Multi-chunk rollout |
| Latent Action Predictor | 32 × 1024 | 210M | Always |
| Flow-Matching Action Decoder | K × G × 10 | 430M | Always |
| **Total (train / rollout / single-chunk)** | | **1.3B / 1.1B / 0.9B** | |

## Data

27,888 h from one protocol: driving 8,741 h, navigation 1,769 h, manipulation 17,378 h. Every trajectory is aligned in time, space and statistics, then passed through a three-stage curation pipeline (single-modal quality, cross-modal consistency, trajectory and segment selection). The full source list is in the paper and on the project page.

## Repository layout

```
src/origin_0/             Inference runtime and asset installer
policy/ORIGIN_0/          XPolicyLab adapter
scripts/robotwin/         RoboTwin launchers and task list
website/                  Project page (static HTML/CSS/JS, English and 中文)
  index.html
  css/  js/               Styles, scripts, and the EN/中文 text (js/i18n.js)
  assets/
    ORIGIN-0.pdf          Technical report
    figures/              Figures rendered from the paper sources
    videos/               Rollout reels for each benchmark and the real-robot demos
  vendor/katex/           Math rendering, served locally
  tools/                  Scripts used to build the figures and reels
  review_server.py        Optional local server with a comment mode for reviewing the page
.github/workflows/        Publishes website/ to GitHub Pages
```

## Run the project page locally

The page is static. Any static server works:

```bash
cd website
python -m http.server 8000
# open http://localhost:8000/
```

Video seeking needs a server that supports HTTP Range requests. `python -m http.server` does not, so use `python review_server.py 8000` instead, or any web server such as nginx. Add `?lang=zh` to the URL to open the Chinese version.

### Install & Download

#### Inference assets

From the repository root, use a dedicated Python 3.12 Conda environment with PyTorch 2.8 and allow 16.7 GB for the assets.

```bash
python -m pip install -r requirements.txt
export ORIGIN_0_ASSETS="$PWD/assets"
origin-download
```

By default, `origin-download` fetches both checkpoints, calibration files and statistics from [ZYT-AI/ORIGIN-0](https://huggingface.co/ZYT-AI/ORIGIN-0/tree/13c9c1d0f0297b627563c0590bee55908af4d345) and the UMT5 encoder and tokenizer from [Wan-AI](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e). It checks [all ten files](src/origin_0/assets.sha256) against their SHA-256 hashes.

Use `origin-download --offline` to verify installed files or `origin-download --archive /path/to/Robotwin_posttrain.zip` to supply a local policy ZIP.

### Inference

Select a checkpoint for both single-frame inference and the [RoboTwin benchmark](#robotwin).

| `ORIGIN_0_VARIANT` | Installed checkpoint |
|---|---|
| `robotwin_clean` (default) | `assets/robotwin/inference/Robotwin_posttrain.pt` · post-trained on RoboTwin |
| `cotrain_pretrain_robotwin` | `assets/shared/pretrained/Cotrain_pretrain.pt` · co-trained on manipulation and driving |

Run a [sample observation](scripts/robotwin/example_observation.py) without a simulator. Use a BF16-capable GPU or replace `--device cuda` with `--device cpu`.

```bash
export ORIGIN_0_VARIANT=robotwin_clean
# export ORIGIN_0_VARIANT=cotrain_pretrain_robotwin
python scripts/robotwin/example_observation.py > observation.json
origin-infer observation.json --device cuda > actions.json
```

Each prediction returns 15 dual-arm actions. For streaming, reset the [policy](src/origin_0/inference.py) at the start of each episode, observe at 15 Hz and predict every 15 steps.

### Benchmark

#### RoboTwin

From the policy environment, install the [XPolicyLab adapter](policy/ORIGIN_0). The installer fetches the pinned RoboTwin and XPolicyLab checkouts if missing. Use a fresh checkout when upgrading.

```bash
export ROBOTWIN_ROOT="$PWD/../RoboTwin"
bash scripts/robotwin/install_adapter.sh
```

Complete the [simulator setup](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) in a separate environment, including assets and rendering. Return to the policy environment and set your simulator name and GPU indices. The single-task example uses GPU 0 for both the policy and the simulator.

```bash
export POLICY_ENV="$CONDA_PREFIX" SIM_ENV=RoboTwin GPU_LIST=0,1
bash scripts/robotwin/eval_task.sh adjust_bottle demo_clean 1 0 0 "$POLICY_ENV" "$SIM_ENV"
```

Check the schedule with `--dry-run`, then run both domains with the [selected checkpoint](#inference).

```bash
bash scripts/robotwin/eval.sh --dry-run
bash scripts/robotwin/eval.sh
```

Clean/seen and Randomized/unseen each cover 50 tasks × 100 valid episodes with expert filtering and 15 Hz end-effector control. Read each task’s `_result.txt` under `$ROBOTWIN_ROOT/eval_result/`. The scores at the top of this page come from the technical report.

## Citation

```bibtex
@techreport{origin0_2026,
  title       = {ORIGIN-0: Embracing Action-Centric Physical AI Pretraining},
  author      = {{ZYT AI Team}},
  institution = {ZYT AI},
  year        = {2026},
  month       = {dec}
}
```

## Contact

jacky.zhou@zyt.com

## License

See [LICENSE](LICENSE).
