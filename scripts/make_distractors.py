"""Generate deterministic look-alike distractor documents (prefix bg_) next to the hand-written sample docs.
Usage: python scripts/make_distractors.py [n_companies]"""
import random, sys
from pathlib import Path

out = Path(__file__).parent.parent / "data" / "sample"
for p in out.glob("bg_*.md"):
    p.unlink()
rnd = random.Random(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 14

prefixes = ["Lumen", "Quasar", "Fathom", "Tessera", "Brightpath", "Halcyon", "Mirage", "Vantor", "Solace", "Kinetic",
            "Aurelia", "Ironleaf", "Pebble", "Cobalt", "Nimbus", "Zephyr", "Marlow", "Tundra"]
suffix = ["Gadgets", "Devices", "Systems", "Wear", "Audio", "Mobility", "Labs"]
first = ["Elena", "Tomas", "Priya", "Jonas", "Mei", "Samir", "Clara", "Anton", "Yuki", "Rafael", "Nadia", "Hugo", "Leila", "Oskar"]
last = ["Brandt", "Castillo", "Iyer", "Lindqvist", "Tanaka", "Haddad", "Moreau", "Petrov", "Santos", "Novak", "Aalto", "Duarte"]
cities = ["Berlin", "Madrid", "Vienna", "Helsinki", "Prague", "Dublin", "Lyon", "Gdansk", "Zagreb", "Utrecht", "Bergen", "Turin"]
unis = ["University of Leuven", "University of Graz", "University of Aarhus", "University of Bologna", "University of Lund", "University of Kraków"]
products = ["smart ring", "fitness band", "wireless earbuds", "home hub", "e-bike display", "action camera", "smart lamp"]
chips = ["Photon", "Cadence", "Ferrite", "Quill", "Vector", "Helix", "Argon", "Lattice"]
fund = ["Granite Partners", "Blue Harbor Ventures", "Meridian Capital", "Ostrich Fund", "Redwood Angels", "Polar Equity"]
mgr_city = ["Zurich", "Amsterdam", "Stockholm", "Milan", "Brussels", "Copenhagen"]

used = set()


def name(pool_a, pool_b, sep=" "):
    while True:
        n = sep.join([rnd.choice(pool_a), rnd.choice(pool_b)])
        if n not in used:
            used.add(n)
            return n


def w(fn, text):
    (out / f"bg_{fn}.md").write_text(text)


for i in range(N):
    co = name(prefixes, suffix)
    slug = co.lower().replace(" ", "_")
    founder = name(first, last)
    startup = name(prefixes, ["Labs", "Dynamics", "Works", "Silicon"])
    s_founder = name(first, last)
    chip = rnd.choice(chips) + rnd.choice(["Mind", "Core", "Edge"])
    prod = rnd.choice(products)
    uni = rnd.choice(unis)
    inv = rnd.choice(fund) + f" {i}" if False else rnd.choice(fund)
    new_co = name(prefixes, ["Power", "Cells", "Energy"])
    days = rnd.choice([7, 10, 14, 21, 45, 60])
    ship = rnd.randint(2, 9)
    price = rnd.choice([29, 39, 59, 79, 99])
    code = rnd.randint(1000, 9999)
    yr = rnd.randint(2012, 2022)

    w(f"{slug}_refunds", f"# {co} Refund Policy\n\nCustomers may return any {co} device within {days} days of delivery for a full reimbursement. "
                          f"Items damaged by the customer are not eligible for a refund. Refunds are issued to the original payment method within {rnd.randint(3,12)} business days.\n")
    w(f"{slug}_shipping", f"# {co} Shipping\n\nStandard shipping takes {ship}-{ship+3} business days within the EU. Express shipping takes 1-2 business days and costs {rnd.choice([12,15,18,20])} euros. "
                           f"Orders over {rnd.choice([80,100,120,150])} euros ship free.\n")
    w(f"{slug}_errors", f"# {co} Error Codes\n\nE-{code}: Sensor calibration failed. Hold the power button for {rnd.choice([8,10,15])} seconds to reset.\n\n"
                        f"E-{code+rnd.randint(1,60)}: Firmware mismatch. Reinstall the firmware from the {co} support portal.\n")
    w(f"{slug}_company", f"# {co}\n\n{co} is a consumer electronics company headquartered in {rnd.choice(cities)}. In {yr+rnd.randint(3,8)} {co} acquired {startup}, "
                         f"a startup that builds {rnd.choice(['battery controllers','radio modules','display drivers'])}, for {rnd.randint(20,120)} million euros. "
                         f"The company sells a {prod} and related accessories.\n")
    w(f"{slug}_founder", f"# {founder}\n\n{founder} is the founder of {co} and served as its chief executive until {rnd.randint(2022,2026)}. "
                         f"{founder.split()[0]} studied computer science at the {uni}. Before starting {co} in {yr}, {founder.split()[0]} led the firmware team at {rnd.choice(prefixes)} Systems.\n")
    w(f"{slug}_{startup.lower().replace(' ','_')}", f"# {startup}\n\n{startup} was started by {s_founder} in {rnd.randint(2015,2020)} in {rnd.choice(cities)}. Its flagship product is the {chip} controller, "
                                                  f"a low-power chip that powers the {co} {prod}.\n")
    w(f"{slug}_{s_founder.lower().replace(' ','_')}", f"# {s_founder}\n\n{s_founder} left {startup} in {rnd.randint(2021,2024)} to create {new_co}, a solid-state battery startup based in {rnd.choice(cities)}. "
                                                      f"{new_co} is funded by {inv}.\n")

for f in fund:
    mgr = name(first, last)
    w(f"{f.lower().replace(' ','_')}", f"# {f}\n\n{f} is a venture capital firm headquartered in {rnd.choice(mgr_city)} and managed by {mgr}. "
                                       f"In {rnd.randint(2022,2025)} it invested {rnd.randint(10,60)} million euros in a battery technology startup.\n")

# near-miss error codes for the hand-written E-4471 / E-5023 questions
for n, (c, d) in enumerate([("E-4417", "Display driver timeout. Disconnect the charger and wait 30 seconds."),
                             ("E-4470", "Bluetooth stack crashed. Toggle airplane mode."),
                             ("E-4477", "Storage index rebuild required. Connect to the desktop updater."),
                             ("E-5032", "Battery temperature warning. Stop charging and let the device cool.")]):
    w(f"nearmiss_{n}", f"# Legacy Gadget Error {c}\n\n{c}: {d} This applies only to legacy accessory hubs.\n")
print(len(list(out.glob('*.md'))), "documents in", out)
