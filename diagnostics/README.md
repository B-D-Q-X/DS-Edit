Run python diagnostics/audit.py to reproduce the extended component, category, attribute and sensitivity summaries with NumPy. The records contain numeric values for the matched runs. Empty background scores are excluded per metric. The original SD3.5 sampling procedure is described in the supplement.

For fresh non-target attribute scores install OpenAI CLIP (openai-clip==1.0.1), supply the ViT-B/16 checkpoint, and provide corresponding PNG images for C (without projection) and E (full), named by 12-digit ID.

    python diagnostics/probe.py --pie data --weights models/ViT-B-16.pt --without results_C/edited --full results_E/edited --out measured.json

The probe uses full images and the observed/alternative text triplets from inputs/pairs.json. It reads no ground-truth spatial masks. The default generate.py produces E. To reproduce C use the same setup with a zero-column basis at every layer. To disable norm recovery set ctl.recover to False immediately before direct_inversion inside the intervention context. The fixed comparison uses nine ordered pairs on a blue vase and a white chair: smooth metal/rusty metal, plastic/wooden, glossy/matte, round/square, wide/narrow, tall/short, against a plain wall/in a forest, in a studio/on a street, on a plain floor/on patterned tiles. For the sensitivity sweep s000, s015, s025, full, s045 and s055 denote anchor strengths 0, .015, .025, .035, .045 and .055. The zero-strength result reuses no_anchor.

To generate and score a single diagnostic variant on the 20 study IDs:

    python diagnostics/replay.py no_recovery generate --pie data --models models --out run_nr
    python diagnostics/replay.py no_recovery score --pie data --models models --out run_nr

Use a different output directory for each variant. Valid names are s000, s015, s025, full, s045, s055, no_recovery, fixed and mid. Replace the variant with no_basis to generate C for all 700 images for the attribute probe. Run the main generate.py separately for all 700 E images. The replay wrapper recomputes shared setup per configuration, while the original experiment shared inversion across configurations. It uses the cached input texts and study IDs, never outcome values, for generation.

readout.npz contains two feature RMS traces (swan 221000000007 and pose 512000000000) with axes layer [6,12,18], step, y and x. The swan_projection array is indexed by step, layer [2,8,14], token and channel. Channels store protected norm, residual norm, recovered norm, original norm and spatial weight. Load with numpy.load(..., allow_pickle=False).
