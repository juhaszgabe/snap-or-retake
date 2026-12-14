# Snap or retake, on the phone

A page that takes a photograph of a page with the phone's camera and tells, on
the phone itself, whether it is readable enough: the usability the network
predicts, and "Snap" or "Retake" against a threshold you can move. The
photograph never leaves the phone. The model is served from your laptop on your
own network only: weights are never published (the course's rules), and the
`.onnx` files are kept out of git by `.gitignore`.

| file | what |
|---|---|
| `index.html` | the page: camera, preprocessing, ONNX Runtime Web (WebAssembly), the verdict and the timings |
| `preprocess.js` | `src/data.py`'s letterbox in JavaScript: grey, area averaging to the canvas, mid-grey border |
| `serve.py` | serves this folder and the model to the phone (Python standard library only) |
| `../scripts/export_onnx.py` | a checkpoint as ONNX, with the sigmoid, checked against PyTorch; optionally INT8 |
| `../scripts/phone_parity.py` | how much the phone's preprocessing moves the predictions, on a validation fold |

## 1. Export the model

Any square-canvas checkpoint works. The quarter-turn model
(`convnext_tiny_768_aug_lwb_rot90`, the landscape half of the selected
submission) suits a phone best, since it was trained on pages turned every way:

```bash
pip install onnx onnxruntime
python scripts/export_onnx.py models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_foldall_seed42.pt \
    --out models/phone/model.onnx --check 20 --int8
```

This writes `model.onnx` (about 106 MiB) and `model.int8.onnx` (about 32 MiB),
each with a `.json` next to it, and prints how far ONNX Runtime is from PyTorch
and the CPU time per photograph.

## 2. Measure the preprocessing (optional)

Training read a 1024 px copy made by PIL; the phone shrinks the photograph in one
step. With a fold checkpoint, on the photographs it never saw:

```bash
python scripts/export_onnx.py models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_fold2_seed42.pt \
    --out models/phone/fold2.onnx --check 0 --int8
python scripts/phone_parity.py models/phone/fold2.onnx \
    --val models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_fold2_seed42_val.csv --limit 200
```

`preprocess.js` itself matches OpenCV's area averaging within one grey level
(checked on synthetic images of 1000 × 700 up to 4032 × 3024 px).

## 3. Serve it to the phone

```bash
python phone/serve.py --model models/phone/model.onnx       # or model.int8.onnx: a third of the download
```

It prints `http://<laptop address>:8000/`. Open that on the phone, on the same
Wi-Fi. On Windows, allow Python through the firewall for private networks when
asked. The first visit downloads the model; then each photograph takes a few
seconds on the phone (one WebAssembly thread; the page shows the times).

The page loads ONNX Runtime Web 1.20.1 from the jsDelivr CDN, so the phone needs
internet for that one script; the model, the photographs and the predictions
stay on the laptop and the phone.
