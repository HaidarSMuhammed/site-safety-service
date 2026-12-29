# Site safety service: running and maintaining a detection model

A detector that checks helmets and vests, turned into a service with an ONNX export, a release gate, a model registry and a drift monitor. The exported model gives the same verdicts as PyTorch on all 200 test images and answers faster on a 4-core CPU. The drift monitor notices every simulated change of the camera image, but its alarm means "the images changed", not "the model got worse".

![Alarm per signal and model quality as the images are blurred](results/hero.gif)

The animation shows Gaussian blur at three radii. At 1 px the sharpness signal already fires in every window while the model's own confidence has not moved; missing-helmet recall has dropped by 0.05. Only the clean images and the three radii were measured; the motion between them is for reading.

The detector itself (RT-DETRv2, ResNet-18) comes from my [site-safety-vision](https://github.com/HaidarSMuhammed/site-safety-vision) project, where its training and results are described. This project is about what happens after training.

## The path of a release

```mermaid
flowchart LR
    W[trained weights] --> E[ONNX export<br/>and quantisation]
    E --> P{parity with<br/>PyTorch}
    P -- differs --> X[stop]
    P -- same --> V[evaluation on<br/>the fixed test set]
    V --> R[(MLflow<br/>registry)]
    R --> G{release gate}
    G -- rejected --> L[reason recorded]
    G -- passed --> C[champion]
    C -- deploy --> S[FastAPI service]
    S --> M[metrics, logs,<br/>drift monitor]
    M -. alarm: a person looks .-> V
    C -. rollback .-> R
```

## Results

All timings are one image, forward pass only, on 4 threads of an Intel Xeon at 2.20 GHz (a Kaggle CPU). Quality is measured on the same 200 test images.

### Export and quantisation

ONNX Runtime and PyTorch agree within the stated tolerance (1 px per box, 0.01 per score) on 200 of 200 images. The largest differences were 0.008 px and 0.0002, and no verdict changed.

| Model | File | Latency p50 / p95 | mAP50 | Missing-helmet recall | Missing-vest recall | Gate |
|---|---|---|---|---|---|---|
| PyTorch | 40.3 MB (float16) | 657 / 723 ms | 0.806 | 0.780 | 0.773 | reference |
| ONNX float32 | 80.7 MB | 509 / 552 ms | 0.806 | 0.780 | 0.773 | champion |
| ONNX int8 dynamic | 68.0 MB | 483 / 551 ms | 0.781 | 0.672 | 0.703 | rejected |
| ONNX int8 static | 34.9 MB | 586 / 628 ms | 0.780 | 0.706 | 0.703 | rejected |

- **ONNX float32 takes 23% less time than PyTorch** at the median. Its file is twice as large only because the PyTorch weights were saved in float16.
- **Int8 did not pay off here.** Dynamic quantisation was 5% faster at the median, equal at p95, and lost 0.11 of the missing-helmet recall (138 workers found became 119 of 177). Static quantisation halved the file, was 15% slower and lost 0.07. This holds for this CPU and this quantisation setup (dynamic: matrix products only; static: convolutions and matrix products, ranges from 32 development images), not for int8 in general.
- The source project reports one more missing helmet found (139 instead of 138). It was scored on a GPU with mixed precision, the likely reason.

### Release gate

A candidate is registered in MLflow and becomes `champion` only if it passes the rules in [`gate.json`](gate.json) against the current champion on the same test images, identified by a hash of their pixels and labels. Every decision is recorded with its reason ([`results/registry.json`](results/registry.json)).

| Rule | Value |
|---|---|
| Floors | missing-helmet recall 0.70, missing-vest recall 0.65, mAP50 0.70 |
| Largest drop against the champion | recall 0.02, precision 0.05, mAP50 0.01 |
| Latency p95 | at most 1500 ms |

![The champion and three rejected candidates against the allowed drop](results/gate.png)

The fourth candidate, the same model with a score threshold of 0.7, was built to be rejected, as a test of the gate. Its mAP50 is unchanged while recall falls from 0.780 to 0.548, which is why the gate looks at the alarms and not only at the detection score.

These thresholds were chosen for this project. **They are not a safety standard.** Also, every candidate is scored on the same 200 images, and each decision wears that test set out a little: after enough candidates, one will pass by luck. A real setup would choose candidates on separate development data, keep a release set that is rarely used and regularly renewed with labelled images from the site, and judge a drop with its uncertainty (a recall margin of 0.02 is only three or four workers here).

Rollback gives the alias back to the version that the champion replaced. It is covered by unit tests; in the recorded run it was refused, correctly, because there was no earlier champion.

### Deployment

Every version gets its own folder, and a small file names the live one:

    deploy/versions/1/    model.onnx, release.json, drift_reference.json
    deploy/versions/2/
    deploy/current        "2"

`make deploy` copies the champion into a staging folder, compares it with the hash in the registry, moves it to its version folder and only then replaces `current`. Replacing one file is a single step for the file system, so the service finds the old version or the new one, never a half-copied model. The tests kill the deploying process during the download, before the check, before the move and before the switch; the old version still loads each time. Power loss was not tested.

Rollback uses the version that is still on disk, after checking its hash again. Old versions are not deleted automatically, and each one takes about 81 MB. `current` is a file and not a symbolic link because links need extra rights on Windows.

### Drift monitor

The service cannot know its own accuracy, because new images have no labels. The monitor therefore compares a window of 50 requests with reference images in five label-free signals: brightness, contrast, sharpness, number of detections and mean confidence. A signal drifts if a Kolmogorov-Smirnov test is significant after Holm correction (p < 0.01) and Cliff's delta is at least 0.3.

To measure the monitor itself, five changes were simulated at three strengths. Each of 500 trials compares a random window of 50 images with the clean versions of the other 150, so no image is on both sides.

| Images in the window | Windows with an alarm |
|---|---|
| Undisturbed | 0.2% (0% with 100 development images as reference) |
| All changed, any of the 15 conditions | 100% |

What the changes cost, and which signals saw them (strength 1 / 2 / 3):

| Change | mAP50 (clean 0.806) | Missing-helmet recall (clean 0.780) | Windows where confidence fires |
|---|---|---|---|
| Dusk | 0.800 / 0.778 / 0.740 | 0.774 / 0.785 / 0.740 | 0% / 0.4% / 10% |
| Fog | 0.800 / 0.797 / 0.773 | 0.780 / 0.780 / 0.740 | 0% / 0% / 1% |
| Blur | 0.776 / 0.701 / 0.456 | 0.729 / 0.627 / 0.412 | 0% / 73% / 100% |
| Low resolution | 0.761 / 0.714 / 0.585 | 0.723 / 0.638 / 0.520 | 3% / 61% / 100% |
| Noise | 0.789 / 0.749 / 0.609 | 0.768 / 0.723 / 0.672 | 0.4% / 17% / 100% |

- **An alarm is not a loss of quality.** Weak dusk costs almost nothing (mAP50 0.800) and still raises an alarm in every window. The alarm is a reason to look and to label some new images.
- **The model's confidence is a late signal, or none.** At the weakest strength of every change, a pixel signal already fires in every window. Confidence stays silent at 1 px blur, and fires in only 10% of the windows at the strongest dusk, although vest-alarm precision has fallen from 0.88 to 0.78 there.
- **A few bad images hide among good ones.** When only 10 or 20% of a window is changed, at most 16% of the windows raise an alarm, even at the strongest change. This follows from the rule: a change in a share of the window below 0.3 can hardly reach an effect size of 0.3. If several cameras are mixed into one window, one bad camera stays hidden, so **monitor each camera separately**.

![Alarm rate when only part of the window is changed](results/shares.png)

Read these rates with care: the windows are drawn again and again from the same 200 images, so they are not independent data, and the changes are simulated, not filmed. All numbers are in [`results/drift.json`](results/drift.json).

### Load

One service process, 80 requests per level, client and service on the same 4 cores ([`results/loadtest.json`](results/loadtest.json)). No request failed.

| Clients | Images per second | Latency p50 | Latency p95 |
|---|---|---|---|
| 1 | 1.64 | 0.60 s | 0.65 s |
| 2 | 1.66 | 1.20 s | 1.31 s |
| 4 | 1.86 | 2.16 s | 2.48 s |
| 8 | 1.90 | 4.18 s | 4.61 s |

Throughput stays below 2 images per second, and more clients mostly add waiting time. This is enough for occasional snapshots, not for video; that needs a GPU or a smaller model.

## The service

| Endpoint | Returns |
|---|---|
| `POST /check` | one entry per worker: box, score, helmet, vest, verdict (`ok`, `missing`, `unclear`) |
| `GET /health` | liveness |
| `GET /version` | model hash, registry version, threshold, metrics it was released with |
| `GET /metrics` | Prometheus: requests, latency, detections, confidence, verdicts, drift |

The image is the raw request body, not a form, so it stays in memory and is never written to disk:

    curl -H "Content-Type: image/jpeg" --data-binary @site.jpg http://127.0.0.1:8000/check

Uploads are limited to JPEG, PNG and WebP, 10 MB and 40 million pixels. The log has one line per request with numbers only: no image content, file names or addresses. The service has no authentication, so it belongs behind something that has.

### Container, monitoring stack and CI

The GitHub Actions workflow passes: it runs the lint and the tests, builds the Docker image, starts the container and sends it one image. That smoke test uses a tiny random model, so the trained detector has not been run inside the container. **Docker Compose with Prometheus and Grafana has not been run yet** and should be read as untested.

- `Dockerfile`: two stages, ONNX Runtime without PyTorch, a non-root user and a health check. The model is mounted, not baked in.
- `docker-compose.yml`: the service, Prometheus and Grafana with a provisioned dashboard, bound to the local machine.
- `.github/workflows/ci.yml`: lint, tests, image build and a smoke test of the container with a tiny random model.

## Run

The weights are not in this repository. Train them with [site-safety-vision](https://github.com/HaidarSMuhammed/site-safety-vision) and copy its `weights/` folder here. Install PyTorch and torchvision for your platform first.

    pip install -r requirements.txt
    make test lint       # no weights or downloads needed
    make quick           # the whole path on 20 images
    make export          # downloads the data (648 MB); ONNX, parity, quantisation
    make release         # evaluate, register and gate the four candidates
    make deploy          # check the champion and make it the live version in deploy/
    make monitor         # measure the drift monitor
    make load            # load test
    make serve           # run the service on port 8000
    make drift-check     # compare the last logged requests with the reference
    make rollback        # back to the previous champion, if there is one
    make visuals         # figures from results/
    make up              # container, Prometheus, Grafana (needs Docker)

Without `make`, the [`Makefile`](Makefile) lists the underlying Python commands. A newly deployed model is loaded when the service restarts.

## Tests

`python -m pytest` uses a tiny randomly initialised model of the same architecture, so it needs no weights. It covers the verdict rules, the parity check, the gate, promotion, rollback and deployment on a real MLflow store, the drift statistics, upload errors and the HTTP endpoints. Tests whose packages are missing are skipped.

## Data

[Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), CC BY 4.0: 1,000 images, 12 classes. Its documentation says that it combines collected and **generated** images and that part of the annotation was automatic. The 200 published validation images are the test set here, as in the source project; 100 images from the training part are the development set.

## Limitations

- The detector misses about one missing item in five (see the source project). It is a helper for a person who watches the site, not a replacement.
- 200 test images from the same source as the training images; nothing from a real camera.
- Latency and load were measured on one shared cloud CPU, in one run.
- The live monitor repeats its test every 10 requests, so false alarms add up over time; the 0.2% is for a single window.
- The monitor's reference comes from the test images. A deployment should collect its own reference from each camera.
- A change that moves none of the five signals, such as a new kind of helmet or a new camera angle with similar pixel statistics, can pass unnoticed.
- The export uses PyTorch's older TorchScript exporter, which is deprecated.
- Filming people at work needs a legal basis and their information.

## References

- W. Lv et al., "RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer", 2024.
- S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure", Scandinavian Journal of Statistics, 1979.
- N. Cliff, "Dominance Statistics: Ordinal Analyses to Answer Ordinal Questions", Psychological Bulletin, 1993.
- S. Rabanser, S. Günnemann, Z. Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019.
