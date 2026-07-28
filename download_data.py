"""Download the three public datasets used in the experiments.

Run once before run_forecast.py / run_theory.py. Files are placed under ../data/
matching the paths expected by datasets.py.
"""
import os, io, zipfile, urllib.request

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA, exist_ok=True)

SOURCES = {
    "beijing.zip": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
    "airquality.zip": "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
}
# The appliance-energy CSV is fetched directly (UCI's stored zip is large and flaky).
ENERGY_CSV = ("https://raw.githubusercontent.com/LuisM78/"
              "Appliances-energy-prediction-data/master/energydata_complete.csv")


def fetch(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    for name, url in SOURCES.items():
        sub = name.replace(".zip", "")
        out = os.path.join(DATA, sub)
        os.makedirs(out, exist_ok=True)
        print("downloading", name, "...")
        data = fetch(url)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(out)
    print("downloading energy_appliances.csv ...")
    with open(os.path.join(DATA, "energy_appliances.csv"), "wb") as f:
        f.write(fetch(ENERGY_CSV))
    print("done. data in", os.path.abspath(DATA))


if __name__ == "__main__":
    main()
