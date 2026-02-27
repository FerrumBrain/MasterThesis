1. Run: 
    ```
    inference-deployment create -- --config-path configs/code_modeling \
      --config-name example-10min \
      namespace=code-modeling \
      model.served_model_name=tkudas-<MODEL_NAME> \
      model.model_path="<PATH_TO_THE_MODEL>" \
      autoscaler.idle_seconds=6000
    ```
2. Wait for `watch -n 10 inference-deployment list -n code-modeling --check-litellm` to show `litellm: ok`. For logs refer to `kubectl logs deployment/vllm-tkudas-<MODEL_NAME> -f`
3. Specify MODEL_NAME and MODEL_DIR in the `run_crux_eval.py`
4. Run `run_crux_eval.py`

For codeforces eval you also need to do:
```
docker run -d \
  --platform=linux/amd64 \
  --name piston_worker \
  -v piston-packages:/piston/packages \
  -e PORT=2000 \
  -e PISTON_COMPILE_TIMEOUT=60000 \
  -e PISTON_RUN_TIMEOUT=60000 \
  -e PISTON_OUTPUT_MAX_SIZE=1000000000 \
  -e PISTON_MAX_FILE_SIZE=1000000000 \
  -e PISTON_DISABLE_NETWORKING=true \
  -e PISTON_REPO_URL=https://github.com/guipenedo/piston/releases/download/pkgs/index \
  -p 2000:2000 \
  ghcr.io/engineer-man/piston@sha256:63b5654156a89c5a2ad281aface21416615d62ec056d88efe8fcd307ce73575a

curl -X POST http://localhost:2000/api/v2/packages -H "Content-Type: application/json" -d '{"language": "codeforces", "version": "1.0.0"}'

curl http://localhost:2000/api/v2/packages
```