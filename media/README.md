# Inside one prediction

[Watch the workshop](https://dmoliveira.github.io/transformer-forge-llms-from-scratch/workshop.html) · [Film](../docs/lessons/one-prediction.mp4) · [Captions](../docs/lessons/one-prediction.vtt)

The silent animation uses six hand-coded Canvas scenes. A single example moves through the target shift, causal mask, softmax, weighted values, cross-entropy and a decode step. The probabilities and values are illustrative. The fourth workshop exercise reads the actual matched training reports.

## Rebuilding the media

Rendering is optional. The GitHub Pages files are static and no browser dependencies are needed to train the models. To regenerate the media, use Node.js, FFmpeg with libx264, and Playwright with Chromium. Run from the repository root. One way to keep renderer dependencies outside the project is to use a temporary directory.

```sh
renderer_dir="$(mktemp -d)"
npm install --prefix "$renderer_dir" playwright
"$renderer_dir/node_modules/.bin/playwright" install chromium
NODE_PATH="$renderer_dir/node_modules" node media/prediction.cjs
```

If Chromium is already installed, set `CHROMIUM_PATH` to the executable and skip the install command for Chromium. The renderer uses system fonts, so text width and video bytes can differ by platform.

The script writes the MP4, JPEG poster and WebVTT track under `docs/lessons/`. Frames pass to FFmpeg in memory. For a six-frame preview, append `--preview` and run in an empty directory using the absolute path to the script. It writes six PNG stills to the current directory.

The film runs for 48 seconds at 18 frames per second. Check the caption boundaries, the [HTML transcript](../docs/workshop.html) and the [interactive calculations](../docs/lessons/workshop.js) when changing an example. The 32-position cache boundary follows the Mini checkpoints and the [native implementation](../gpt/model.py).
