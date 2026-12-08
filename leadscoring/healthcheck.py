"""Vérification de santé du conteneur Docker : l'application ou l'API répond-elle ?"""
import sys
import urllib.request

URLS = ("http://localhost:8501/_stcore/health", "http://localhost:8000/health")

for url in URLS:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200:
                sys.exit(0)
    except OSError:
        continue
sys.exit(1)
