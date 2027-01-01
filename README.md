# BERT News API for Render

## Deploy a small demo

1. Extract the ZIP and put its contents at the root of a GitHub repository. You should see `render.yaml`, `build.sh` and `bert_news_api.py` on the repository home page.
2. Open the [Render Dashboard](https://dashboard.render.com/). Select **New → Blueprint**, connect the repository and pick the branch containing these files.
3. Review the proposed service and confirm the **Free** instance. Choose **Deploy Blueprint**. The build downloads the public [BERT classifier](https://huggingface.co/sithum8363/new_classifiaction_bert) at a fixed revision and converts it to an 8-bit ONNX model. No model upload or Hugging Face token is needed while the repository stays public.
4. Open the assigned URL. A working root path returns `News API Running`. Open `/news` to check the external feed. Test `/predict` separately so a feed outage cannot hide a model problem.

The service is a JSON API. The homepage is a health check. A web frontend can call the routes below. The API is public and has no authentication. You can set `CORS_ORIGIN` to your frontend origin, such as `https://your-site.example`. CORS alone does not limit access from other clients.

## Test from PowerShell

Replace the URL with the actual service URL shown by Render.

```powershell
$base = "https://YOUR-SERVICE.onrender.com"
$body = @{ text = "Heavy showers are expected in Kandy this evening." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType "application/json" -Body $body
$news = Invoke-RestMethod -Uri "$base/news"
$news | Select-Object -First 3
if ($news.Count -gt 0) { Invoke-RestMethod -Uri "$base/news/$($news[0].id)" }
```

| Route | Response |
| --- | --- |
| GET / | Health message |
| POST /predict | Numeric class ID and a softmax confidence score for the submitted text |
| GET or POST /news | Classified Hiru English news articles cached for five minutes |
| GET /news/{id} | An article in the current feed, selected by its Hiru ID |

The checkpoint provides six generic IDs, 0–5. A verified mapping is needed for named topics. A confidence score is not an accuracy measurement.

## Settings

The Blueprint selects Python 3.12.12, one Gunicorn worker, four HTTP threads and one inference thread. It sets `MAX_ARTICLES=12` to limit CPU time. Increase it to 100 to request the original feed size. The first request after an idle period or cache expiry can be slow. Render Free can spin down after 15 minutes without requests.

For manual setup, choose a Python **Web Service** with the Free instance, set `PYTHON_VERSION=3.12.12` and `MAX_ARTICLES=12`, and use the following commands.

**Build**

```bash
bash build.sh
```

**Start**

```bash
gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180 --no-control-socket bert_news_api:app
```

## When identical model behavior matters

Local CPU tests used the same 100 news articles for both models. The optimized version agreed with the original top prediction on 95 of them. This comparison measures agreement only. The optimized process peaked at approximately 303 MB combined resident memory in a separate 12-article Gunicorn test. The original process peaked near 981 MB for 100 articles. Memory and speed vary across hosts. The ONNX conversion runs in the build environment, where memory use is higher than at runtime.

For the original FP32 implementation, manually create a separate Python Web Service with **Root Directory** set to `original`, `PYTHON_VERSION=3.12.12`, build command `pip install -r requirements.txt` and the same start command above. Leave `BERT_INT8` unset. Start with 2 GB of RAM. This is a paid option. Confirm costs in the dashboard before deploying. The Free Blueprint only deploys the optimized service.

[Render compute plans](https://render.com/docs/compute-plans) · [Blueprint instructions](https://render.com/docs/infrastructure-as-code) · [Free service limits](https://render.com/docs/free)
