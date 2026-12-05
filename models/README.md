# Try the trained models

Choose HBF when deciding whether to save the KV a request just computed. Choose SSD when deciding whether to save a block leaving GPU memory.

Each ZIP contains 96 ordinary LightGBM text files for seed 17, one per hour of days 4–7. Hour 72 uses observations from the first three days. Each later model uses observations available by the start of its hour. The public examples treat users as new to the model.

| Predictor | What one score means | Recorded setting |
| --- | --- | --- |
| [HBF](hbf-hourly.zip) | Expected later reads per distinct block in the offered suffix | 16:1 capacity exchange, 85% less KV-cache HBM, one drive write per day |
| [SSD](ssd-hourly.zip) | Extra prefix-block reads that saving one evicted block could enable | 48 GB HBM, 1.152 TB SSD, one drive write per day |

Both use Poisson gradient-boosted trees. Earlier examples have a 24-hour weight half-life. The tree count is selected once before day four and kept across hourly fits. This HBF seed uses 21 trees and SSD uses 300.

From the repo root, install the Python requirements and score an example. Here the third turn arrives 80 seconds into the conversation, 10 seconds after the previous turn. In the SSD example, the block has been evicted once before.

```bash
python models/predict.py hbf --turn 2 --age 80 --gap 10
python models/predict.py ssd --turn 2 --age 80 --gap 10 --prior-evictions 1 --prior-touches 3 --residence 40 --since-touch 10
```

Use `--hour 167` for the last fit. The controller uses the score and remaining write allowance to make the final decision. The archives contain the fitted trees. User lookup tables and request-level inputs stay private.
