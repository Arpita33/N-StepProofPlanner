# Target trace kit

Generate logic problems, run target models on them, and view their reasoning traces.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add TOGETHER_API_KEY and/or OPENAI_API_KEY
```

## 1. Generate the data

```bash
cd data_generation
python uniform_depth_generator_v2.py --depths 25,30,35,40 --branches 4 --num_persons 2 \
    --p_forall 0.5 --per_depth_edges --n_train 0 --n_test 4
cd ..
```

This makes 1 problem at each listed depth (`n_test / number of depths`) and writes it to
`data_generation/uniform_depth_curriculum/search_logic_bxd_40_..._depths25-30-35-40_test.parquet`.
No API calls. Use `--d_curr 20` instead of `--depths` to make every depth from 1 to 20.

## 2. Generate the traces

```bash
python scripts/target_trace_viewer.py --depths 25,30,35,40 \
    --data "data_generation/uniform_depth_curriculum/search_logic_bxd_40_4_2_50%forall_uniform_depth_retrying_per_depth_edges_depths25-30-35-40_test.parquet"
```

- Default models: Qwen3.5-9B, gpt-oss-120b, Kimi-K3.1-Pro and GLM-5.3-Flash on Together.
  Choose your own with `--models together:org/model openai:model vllm:model`.
- Without `--data`, it uses the bundled depth 1-20 problems (default `--depths 5,10,15,20`).
- Add `--dry-run` to see which problems would run without calling any API.

Results go to `results/target_parser/trace_viewer/results_<models>__<time>.json`.

## 3. Generate the viewer

Shared viewer with our traces (4 models, depths 5-40):
https://claude.ai/artifact/W3Aur8BqfRf3Jo4Xap899i. Drop your own results files onto it to
compare. The same traces are in `results/target_parser/trace_viewer/viewer_4models_d5-40.html`.

Step 2 also writes `viewer_<models>__<time>.html` next to the results. Open it in a browser.

To combine result files (e.g. yours and a teammate's) into one viewer:

```bash
python scripts/target_trace_viewer.py --from-results results_a.json results_b.json -o viewer.html
```

You can also drop result files onto an open viewer page.
