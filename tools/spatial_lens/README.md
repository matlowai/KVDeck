# Spatial Lens: a 3D view of the cards' memory

A demo from early December. It shows one deck of files in the memory of the card while files are changed. Timings on the pictures are for joining only.

## Start

From a checkout of the repository, point it at a live KVDeck / Helios endpoint (`http://127.0.0.1:8010` by default) and any local workspace directory:

```bash
python3 tools/spatial_lens/server.py \
  --host 127.0.0.1 --port 8765 \
  --backend http://127.0.0.1:8010 \
  --workspace .
```

Then open `http://127.0.0.1:8765/` for the live 3D/2D workspace, **Block Explorer**, **GPU VRAM Map**, **Old vs. New Live Proof**, and **Guided Real-GPU Labs**.

## Pictures

[`tools/spatial_lens/`](./) provides a focused 3D/2D silicon bench demo for guided mid-bus surgery (`Mice → Squirrels → Raccoons` → live swap to `Rabbits` in `0.43 ms` with `0` ghosts) and side-by-side Append-Only vs. KVDeck VRAM comparison.

<details>
<summary>View Spatial Lens 3D Bench &amp; Mid-Bus Swap Screenshots (4 captures)</summary>

1. **Spatial Workspace:** ![KVDeck Spatial Lens 3D Silicon Bench Workspace](../../docs/assets/spatial_lens_workspace.png)
2. **Text-to-KV-Block Highlight (`P27..P29`):** ![Text-to-KV-Block Selection lighting up GPU pages P27..P29](../../docs/assets/spatial_lens_block_highlight.png)
3. **Mid-Bus Swap (`Squirrels → Rabbits`, `0.43 ms`, `0` ghosts):** ![Mid-bus replacement of Squirrels with Rabbits verified live in adjacent chat](../../docs/assets/spatial_lens_midbus_swap.png)
4. **Physical `96 GiB` VRAM Comparison (KVDeck vs. Append-Only):** ![Physical 96 GiB Blackwell GPU VRAM Block Graph comparing New-Way KVDeck vs Old-Way Append-Only](../../docs/assets/spatial_lens_vram_map.png)

</details>
