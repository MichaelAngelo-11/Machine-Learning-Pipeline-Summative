"""Load test. Example:
locust -f locustfile.py --host http://localhost:8000 --users 50 --spawn-rate 5 \
       --run-time 1m --headless --csv results/locust_results/test1
"""
import random
from pathlib import Path

from locust import HttpUser, between, task

SAMPLES = list((Path(__file__).parent / "data" / "test").rglob("*.wav"))


class AudioUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        wav = random.choice(SAMPLES)
        self.name, self.data = wav.name, wav.read_bytes()

    @task(4)
    def predict(self):
        self.client.post("/predict", files={"file": (self.name, self.data, "audio/wav")})

    @task(1)
    def health(self):
        self.client.get("/health")
