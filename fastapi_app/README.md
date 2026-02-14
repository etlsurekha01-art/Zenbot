# ZenithSteel FastAPI — Run Instructions

Prerequisites
- Python 3.8+ installed on the Linux machine.

Verify internal record exists
```bash
ls -l /home/labuser/Zenbot/zenith_product.txt
```

Quick steps to run locally
```bash
cd /home/labuser/Zenbot/fastapi_app

# create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies (uses requirements.txt if present)
if [ -f requirements.txt ]; then
  pip install -r requirements.txt
else
  pip install fastapi uvicorn jinja2 python-multipart
fi

# start the server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open the UI
- In your browser go to: http://localhost:8000
- Dedicated Zenith (ZenBot) UI (official Zenith interactions): http://localhost:8000/zenbot

API usage examples
- Query via curl (form POST)
```bash
curl -s -X POST -F 'query=Price of 8mm' http://localhost:8000/api/query | jq
```

- Example response (JSON)
```json
{"answer":"8mm: ₹51800 per MT"}
```

Notes
- The app reads the internal document at `/home/labuser/Zenbot/zenith_product.txt`.
- All responses are derived only from that internal record. If the record lacks the requested data, the API returns: "I don't have verified information in internal records."
