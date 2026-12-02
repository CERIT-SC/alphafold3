import dataclasses
import os
import sys
import pathlib
from alphafold3.data.tools.k8s_utils import KubernetesExecutor
from alphafold3.common import folding_input


@dataclasses.dataclass(frozen=True)
class GpuTier:
  """GPU job resources for inputs up to max_tokens tokens."""
  name: str
  max_tokens: int | None  # None means no upper limit
  gpu_mem: str  # nvidia.com/gpu.memory of the node must be greater (MiB)
  memory: tuple[str, str]  # RAM request, limit
  unified_memory: bool = False


# Rough practical limits per GPU memory. GPUs with 24 GB are not listed, as
# they cannot be requested as whole GPUs in the cluster. Inputs above 5,000
# tokens run with unified memory, which spills GPU memory into host RAM, so
# they need more RAM and the GPUs with the most memory (H100 NVL, RTX PRO 6000).
GPU_TIERS = (
    GpuTier('48GB', max_tokens=3000, gpu_mem='40000', memory=('64Gi', '128Gi')),
    GpuTier('80GB', max_tokens=5000, gpu_mem='80000', memory=('64Gi', '128Gi')),
    GpuTier('94GB+UM', max_tokens=None, gpu_mem='90000', memory=('128Gi', '320Gi'), unified_memory=True),
)

UNIFIED_MEMORY_ENV = {
    'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
    'TF_FORCE_UNIFIED_MEMORY': 'true',
    'XLA_CLIENT_MEM_FRACTION': '3.2',
}
# XLA autotuning crashes with CUDA_ERROR_ILLEGAL_ADDRESS on large inputs with
# unified memory (seen on RTX PRO 6000 with 6,404 tokens), so it is disabled.
UNIFIED_MEMORY_XLA_FLAGS = '--xla_gpu_autotune_level=0'

POLYMER_CHAIN_TYPES = (folding_input.ProteinChain, folding_input.RnaChain, folding_input.DnaChain)


def count_tokens(fold_input: folding_input.Input) -> int:
  """Approximate the token count as the number of polymer residues.

  Each copy of a chain is a separate chain in the input. Ligands are not
  counted. Foldify shows a notice using the same count (inputSize.ts).
  """
  return sum(len(chain.sequence) for chain in fold_input.chains if isinstance(chain, POLYMER_CHAIN_TYPES))


def select_gpu_tier(tokens: int) -> GpuTier:
  for tier in GPU_TIERS:
    if tier.max_tokens is None or tokens <= tier.max_tokens:
      return tier
  return GPU_TIERS[-1]


def get_gpu_tier_env(tier: GpuTier) -> list[dict[str, str]]:
  if not tier.unified_memory:
    return []

  env = [{"name": name, "value": value} for name, value in UNIFIED_MEMORY_ENV.items()]
  # Setting XLA_FLAGS replaces the image default, so keep the existing flags
  xla_flags = f"{os.environ.get('XLA_FLAGS', '')} {UNIFIED_MEMORY_XLA_FLAGS}".strip()
  env.append({"name": "XLA_FLAGS", "value": xla_flags})
  return env

def get_arg_value(args, arg):
  for i, a in enumerate(args):
    if a == arg:
      return args[i + 1]
    elif a.startswith(f"{arg}="):
      return a.split("=")[1]

  return None

def remove_args(args, to_remove: list[str]):
  for arg in to_remove:
    if arg in args:
      args.remove(arg)
    else:
      for i, a in enumerate(args):
        if a.startswith(f"{arg}="):
          args.pop(i)
          break

  return args

def assert_env_vars(env_vars: list[str]):
  for env_var in env_vars:
    if os.environ.get(env_var) is None:
      raise AssertionError(f"Environment variable {env_var} is not set.")
    
def get_env_vars(env_vars: list[str]):
  return [{"name": env_var, "value": os.environ.get(env_var, "")} for env_var in env_vars]

def main():
  assert_env_vars(["K8S_JOB_NAME", "K8S_NAMESPACE", "K8S_SERVICE_ACCOUNT", "K8S_IMAGE", "K8S_PVC_MOUNTS", "RUN_K8S_JOBS"])
  job_name = os.environ.get("K8S_JOB_NAME")

  cpu_args = sys.argv[1:]
  input_dir = get_arg_value(cpu_args, "--input_dir")
  json_path = get_arg_value(cpu_args, "--json_path")
  metrics_output = get_arg_value(cpu_args, "--metrics_output")
  cpu_args = remove_args(cpu_args, ["--metrics_output"])

  if input_dir is not None:
    fold_inputs = list(folding_input.load_fold_inputs_from_dir(
        pathlib.Path(input_dir)
    ))
  elif json_path is not None:
    fold_inputs = list(folding_input.load_fold_inputs_from_path(
        pathlib.Path(json_path)
    ))
  else:
    raise AssertionError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )
  
  # Assuming only one input/output directory
  cpu_output = fold_inputs[0].sanitised_name()
  print(f"Processing fold input {fold_inputs[0].name}", flush=True)

  executor = KubernetesExecutor(metrics_output=metrics_output or '')

  print("Starting CPU job", flush=True)
  cpu_job = executor.create_job(
    name=f'{job_name}-cpu',
    labels={"job": job_name},
    namespace=os.environ.get('K8S_NAMESPACE', ''),
    service_account=os.environ.get('K8S_SERVICE_ACCOUNT', ''),
    image=os.environ.get('K8S_IMAGE', ''),
    command=['python'],
    args= ["run_alphafold.py"] + cpu_args + ["--norun_inference"],
    env=get_env_vars(["RUN_K8S_JOBS", "K8S_JOB_NAME", "K8S_NAMESPACE", "K8S_SERVICE_ACCOUNT", "K8S_IMAGE", "K8S_PVC_MOUNTS"]) + [{"name": "K8S_METRICS_OUTPUT", "value": metrics_output}],
    pvc_mounts=executor.parse_pvc_mounts(os.environ.get('K8S_PVC_MOUNTS', '')),
    cpu=('50m', '4'),
    memory=('2Gi', '4Gi'),
    gpu=False
  )

  try:
    executor.wait_for_job_to_finish(cpu_job, True)
  except Exception as e:
    raise e
  finally:
    executor.delete_job(cpu_job)

  print("CPU job finished", flush=True) 

  # Update the args so the GPU job starts from the CPU job output
  output_root_dir = get_arg_value(cpu_args, "--output_dir")
  gpu_args = remove_args(cpu_args, ["--json_path", "--input_dir"])
  gpu_args.append(f"--json_path={os.path.join(output_root_dir, cpu_output, cpu_output)}_data.json")
  
  tokens = count_tokens(fold_inputs[0])
  tier = select_gpu_tier(tokens)
  gpu_env = get_env_vars(["K8S_NAMESPACE", "K8S_SERVICE_ACCOUNT", "K8S_IMAGE", "K8S_PVC_MOUNTS"]) + get_gpu_tier_env(tier)

  print("Starting GPU job", flush=True)
  print(f"Input has {tokens} tokens, using GPU tier {tier.name}: GPU memory > {tier.gpu_mem} MiB, "
        f"memory request/limit {tier.memory[0]}/{tier.memory[1]}, unified memory {'on' if tier.unified_memory else 'off'}", flush=True)
  print("Waiting for resources...", flush=True)
  gpu_job = executor.create_job(
    name=f'{job_name}-gpu',
    labels={"job": job_name},
    namespace=os.environ.get('K8S_NAMESPACE', ''),
    service_account=os.environ.get('K8S_SERVICE_ACCOUNT', ''),
    image=os.environ.get('K8S_IMAGE', ''),
    command=['python'],
    args=["run_alphafold.py"] + gpu_args + ["--norun_data_pipeline"],
    env=gpu_env,
    pvc_mounts=executor.parse_pvc_mounts(os.environ.get('K8S_PVC_MOUNTS', '')),
    cpu=('8', '16'),
    memory=tier.memory,
    gpu=True,
    gpu_mem=tier.gpu_mem
  )

  try:
    executor.wait_for_job_to_finish(gpu_job, True, print_metrics=True)
  except Exception as e:
    raise e
  finally:
    executor.delete_job(gpu_job)

  print("GPU job finished", flush=True)
  print("Computation DONE!", flush=True)

  
if __name__ == '__main__':
  main()