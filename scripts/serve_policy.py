"""Serve a LeRobot checkpoint (SmolVLA, ACT, VLA-JEPA incl. LoRA, ...) over openpi's websocket protocol. Runs in env_lerobot.

Same inference path as LeRobot's async policy_server: from_pretrained -> preprocessor (normalise,
tokenise the task) -> predict_action_chunk -> postprocessor (unnormalise) per chunk step.
Batched, so one request serves every sim env:
  request  {"images": {key: uint8 (B, H, W, 3)}, "state": float32 (B, D), "task": str}
  response {"actions": float32 (B, chunk, D)}  absolute joint targets + gripper

  python scripts/serve_policy.py outputs/train/act_so101_tube_camdr_1000_s0/checkpoints/150000/pretrained_model --port 8000
"""

import argparse
import asyncio
import traceback

import torch
import websockets.asyncio.server
import websockets.exceptions
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from openpi_client import msgpack_numpy

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="a pretrained_model directory or Hub id")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
if cfg.use_peft:  # LoRA checkpoint (VLA-JEPA): adapter on top of its base model, merged for inference
    from peft import PeftConfig, PeftModel

    base = get_policy_class(cfg.type).from_pretrained(PeftConfig.from_pretrained(args.checkpoint).base_model_name_or_path, config=cfg)
    policy = PeftModel.from_pretrained(base, args.checkpoint).merge_and_unload()
else:
    policy = get_policy_class(cfg.type).from_pretrained(args.checkpoint)
policy = policy.to(args.device).eval()
device = {"device_processor": {"device": args.device}}
preprocess, postprocess = make_pre_post_processors(
    policy.config, pretrained_path=args.checkpoint, preprocessor_overrides=device, postprocessor_overrides=device
)


@torch.no_grad()
def infer(obs: dict) -> dict:
    images = {f"observation.images.{k}": torch.from_numpy(v).permute(0, 3, 1, 2).float() / 255 for k, v in obs["images"].items()}
    batch = preprocess(
        images | {"observation.state": torch.from_numpy(obs["state"]).float(), "task": [obs["task"]] * len(obs["state"])}
    )
    chunk = policy.predict_action_chunk(batch)
    actions = torch.stack([postprocess(chunk[:, i]) for i in range(chunk.shape[1])], dim=1)
    return {"actions": actions.float().cpu().numpy()}


async def handler(ws):
    packer = msgpack_numpy.Packer()
    await ws.send(packer.pack({"checkpoint": args.checkpoint, "policy": cfg.type}))
    try:
        async for message in ws:
            try:
                await ws.send(packer.pack(infer(msgpack_numpy.unpackb(message))))
            except Exception:
                await ws.send(traceback.format_exc())  # the openpi client raises on a str reply
                raise
    except websockets.exceptions.ConnectionClosed:
        pass  # the eval client exits without a close frame


async def main():
    async with websockets.asyncio.server.serve(handler, "0.0.0.0", args.port, compression=None, max_size=None):
        print(f"serving {cfg.type} from {args.checkpoint} on :{args.port}", flush=True)
        await asyncio.Future()


asyncio.run(main())
