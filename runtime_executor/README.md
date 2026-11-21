# Code Modeling Core
Repository for common research code and experiments 

# Pipeline Launch Instructions

## 1. Evaluation (Docker-based)

To run the evaluation service in a robust way, you should use the Docker-based eval service. This is especially useful for running code execution in a controlled environment.

**Steps:**
1. Open a terminal and (optionally) start a new `tmux` session for stability:
   ```bash
   tmux new -s eval_docker
   ```
2. Navigate to the docker directory:
   ```bash
   cd AntonShapkin/runtime/python/experiments/execution/docker
   ```
3. Run the docker verifier script:
   ```bash
   ./docker_verifier.sh
   ```
   - This script will launch a Docker container named `code-execution-api` and check its health endpoint (`http://localhost:1338/health`).
   - If the container dies or becomes unresponsive, the script will automatically restart it.
   - The container exposes port 1338 for health checks and runs the code execution API.

**Tip:** Always run this in a separate `tmux` or `screen` session so it keeps running in the background.

---

## 2. Prompt-based Approach (Together AI)

If you want to run the prompt-based pipeline using Together AI models, follow these steps:

**Preparation:**
- Add your Together API key to a `.env` file in the root of your project:
  ```
  TOGETHER_API_KEY=your_key_here
  ```

**Pipeline Steps:**
1. **Base Generation:**  
   Generate model answers for all tasks.
   ```bash
   python experiments/1_base_generate.py
   ```
2. **Base Evaluation:**  
   Evaluate the generated answers.
   ```bash
   python experiments/2_base_eval.py
   ```
3. **Trace Collection:**  
   Collect execution traces for generated code.
   ```bash
   python experiments/3_trace_collection.py
   ```
4. **Generate with Traces:**  
   Use traces to generate improved solutions.
   ```bash
   python experiments/4_generate_with_traces.py
   ```
5. **Evaluate Traces:**  
   Evaluate the solutions generated with traces.
   ```bash
   python experiments/5_eval_traces.py
   ```

---

## 3. Training

### Step 1: Dataset Creation

You need to create a dataset with problems, solutions, tests, and traces. Run the following scripts in order:

1. **Regenerate Dataset:**  
   Generates harder versions of tasks and solutions.
   ```bash
   python experiments/data_0_regenerate_dataset.py
   ```
2. **Parse New Dataset:**  
   Parses the generated tasks and solutions into a clean format.
   ```bash
   python experiments/data_1_parse_new_dataset.py
   ```
3. **Generate Solutions:**  
   Uses a model to generate solutions for the parsed problems.
   ```bash
   python experiments/data_2_generate_solutions.py
   ```
4. **Generate Tests:**  
   Generates test cases for the solutions.
   ```bash
   python experiments/data_3_generate_tests.py
   ```
5. **Collect Traces:**  
   Runs the code with tests and collects execution traces.
   ```bash
   python experiments/data_4_collect_traces.py
   ```

**Result:**  
The final dataset file (e.g., `generated_tests_with_traces_iter2.json`) will be used for training.

---

### Step 2: Launch Training

1. **Set Dataset Path:**  
   Edit the file  
   ```
   experiments/kotlin_core/dataset/preprocessing/runtime_preprocessor.py
   ```
   and set the `path_to_file` variable in the `load_dataset` method to the path of your generated dataset (e.g., `generated_tests_with_traces_iter2.json`).

2. **Choose a Training Config:**  
   Training configs are in  
   ```
   experiments/kotlin_core/configs/runtime/
   ```
   Example config files:
   - `main_runtime_bl.yaml`
   - `main_runtime.yaml`
   - `main_runtime_regen.yaml`


3. **Run Training:**  
   Use one of the training scripts in  
   ```
   experiments/kotlin_core/
   ```

---

## 4. Evaluation of Trained Models

After training, evaluate your models using the following scripts:

1. **Base Model Answers:**  
   Generate answers with the base model.
   ```bash
   python experiments/eval_0_base_model_answers.py
   ```
2. **Base Model Evaluation:**  
   Evaluate the base model's answers.
   ```bash
   python experiments/eval_1_base_model_eval.py
   ```
3. **Trace Collection for Baseline:**  
   Collect traces for baseline models.
   ```bash
   python experiments/eval_2_trace_collection.py
   ```
4. **Generate Answers with Regeneration:**  
   Generate answers using the regeneration approach.
   ```bash
   python experiments/eval_3_generate_answers_regen.py
   ```
5. **Evaluate Regeneration:**  
   Evaluate the regenerated answers.
   ```bash
   python experiments/eval_4_regen_eval.py
   ```
6. **Generate Answers with Runtime:**  
   Generate answers using the runtime approach.
   ```bash
   python experiments/eval_5_generate_answers_runtime.py
   ```
7. **Evaluate Runtime:**  
   Evaluate the runtime answers.
   ```bash
   python experiments/eval_6_eval_runtime.py
   ```

---

## 5. Results

- Evaluation results are stored in:
  - `experiments/results_HE/`
  - `experiments/results_mbpp/`
- Each subfolder corresponds to a model and experiment.

---

**For more details on each step, refer to the respective script files and configuration directories.**  
If you need to customize the pipeline, inspect the scripts and configs for additional options and parameters.
