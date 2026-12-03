"""
One entry script for the thermal, IR-drop and electromigration results of one design.

It only reads data that already exists and calls the existing tools. From flow/:
  python3 util/ml/congestion/research.py list
  python3 util/ml/congestion/research.py thermal|irdrop|em --design nangate45/gcd
  python3 util/ml/congestion/research.py demo --design nangate45/gcd
  python3 util/ml/congestion/research.py serve --design nangate45/gcd

demo writes <experiments>/demo/<platform>_<design>/index.html. The other subcommands write nothing.
serve shows the experiments folder to this machine only, for browsers that cannot open the page's links from disk.
"""

import argparse
import base64
import datetime
import errno
import glob
import html
import http.server
import io
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import urllib.parse

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("models", "training", "inference", "reliability"):
    sys.path.insert(0, os.path.join(_HERE, _sub))

import em_core  # noqa: E402
import em_overview  # noqa: E402
import em_ranking  # noqa: E402
import extract_em_segments  # noqa: E402

DEFAULT_BASE = "util/ml/congestion"
MARKER = ".research_demo"
DOCKER_QUERY_TIMEOUT_S = 30
INFERENCE_TIMEOUT_S = 300
# Above extract_em_segments.py's own 3600 s limit on its container, so that limit is reached first.
EXTRACT_TIMEOUT_S = 3900
TOP_N = 5
DEFAULT_PORT = 8765
THERMAL_TITLE = "Heat map (thermal)"
IRDROP_TITLE = "Voltage drop on the power grid (IR drop)"
EM_TITLE = "Wear of the power wiring (electromigration)"
NETWORKS = (("unet32", "U-Net (a common image-to-image network)"), ("fno", "Fourier neural operator (a second network type)"))
CHECK_NAMES = {
    **em_overview.CHECK_NAMES,
    "A1b": "Short links inside cell pins listed in the tool's report: none carries more than the busiest ranked wire on the "
           "lowest layer (this does not cover the links from the grid down to the cells)",
    "A1d": "Share of the tool's report rows matched to a wire or via",
}
GROUP_CAPTION = {
    "train": "trained on this design, so not a test",
    "val": "this design was used to choose which version to keep, so not a clean test",
    "test": "this design was not used to train it or to choose a version",
}
NO_RECORD = "no record of whether it was trained on this design"
THERMAL_LIMITS = (
    "HotSpot, the heat simulator used as the reference, is fed the same power map that the blur and the power-map model use.",
    "The maps are relative: each shows where it is hotter or cooler, not degrees.",
    "The saved model has no training record, so this design may have been in its training.",
)
IRDROP_LIMITS = (
    "The reference is PDNSim, the OpenROAD power-grid analysis tool. It is not a measurement of a real chip.",
    "The maps are relative: each shows where the drop is larger or smaller, not volts.",
    "The stored scores come from networks trained for those test runs, not from a model file on this machine.",
)
STRETCH_QUOTE = "The P1 comparisons therefore say little about the unscaled models."
EM_LIMITS = (
    "The ranking only compares pieces within this design. It says nothing about how long a chip lasts, and it is not a "
    "manufacturing approval check.",
    "Switching activity is assumed, not simulated, and the way power enters the grid is the analysis tool's model.",
    "Short links from the grid into the cells, and metal inside cells, are not ranked.",
)
NOT_THIS = (
    "Not a measurement of any real chip: every reference here is itself a simulation or analysis tool.",
    "Not a manufacturing approval check, and not an estimate of how long a chip lasts.",
    "Not a ranking of methods in general: most figures are for this one design.",
    "The maps are relative; no temperatures or voltages are predicted.",
)


def new_section(title: str, limits=()) -> dict:
    return {"title": title, "status": "not available", "reason": "", "headline": "", "sentences": [],
            "limits": list(limits), "images": {}, "links": {}, "tables": [], "detail": [], "sources": [], "missing": []}


def unavailable(section: dict, reason: str, missing=()) -> dict:
    section.update(status="not available", reason=reason, missing=list(missing) or [reason])
    return section


def parse_design(text: str) -> tuple:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", text or ""):
        print(f"--design must look like platform/design (for example nangate45/gcd), not {text!r}")
        raise SystemExit(2)
    return tuple(text.split("/"))


def design_key(platform: str, design: str) -> str:
    return f"{platform}_{design}_base"


def data_file(args, key: str, kind: str) -> str:
    return os.path.join(args.data_dir, f"{key}_{kind}.npz")


def checkpoint_file(args, name: str) -> str:
    return os.path.join(args.checkpoints_dir, name)


def check_out_dir(out_dir: str) -> None:
    em_core.refuse_protected(out_dir, "--out-dir")
    if os.path.exists(out_dir) and not os.path.isfile(os.path.join(out_dir, MARKER)):
        raise SystemExit(f"--out-dir {out_dir} exists and was not made by this script (no {MARKER} file); nothing was written")


def prepare_out_dir(out_dir: str) -> None:
    check_out_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, MARKER), "w"):
        pass


def run_tool(command: list, timeout: int):
    """None on success, else the last line the tool printed."""
    # A session of its own: grandchildren hold the output pipes, so they have to be killed along with the child.
    proc = subprocess.Popen(command, cwd=em_core.FLOW_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"no result after {timeout} seconds"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
    if proc.returncode == 0:
        return None
    lines = (stderr.strip() or stdout.strip()).splitlines()
    return lines[-1] if lines else f"exit code {proc.returncode}"


def stop_containers(docker: str, out_dir: str) -> None:
    """Kill any container writing to out_dir; killing the docker client leaves its container running."""
    def query(*options):
        return subprocess.run([docker, *options], capture_output=True, text=True, check=True,
                              timeout=DOCKER_QUERY_TIMEOUT_S).stdout.strip()

    mount = '{{range .Mounts}}{{if eq .Destination "/out"}}{{.Source}}{{end}}{{end}}'
    for container in query("ps", "-q").split():
        source = query("inspect", "--format", mount, container)
        if source and os.path.realpath(source) == os.path.realpath(out_dir):
            query("kill", container)


def png(arr: np.ndarray) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    plt.imsave(buf, np.kron(arr, np.ones((3, 3))), cmap="inferno", vmin=0, vmax=1, origin="lower", format="png")
    return base64.b64encode(buf.getvalue()).decode()


def span01(arr: np.ndarray) -> np.ndarray:
    span = float(arr.max() - arr.min())
    return (arr - arr.min()) / span if span > 0 else np.full_like(arr, 0.5)


def comparison_text(first: str, first_error: float, second: str, second_error: float, reference: str) -> str:
    if first_error < second_error:
        return f"On this design {first} is closer to {reference} than {second}."
    if second_error < first_error:
        return f"On this design {second} is closer to {reference} than {first}."
    return f"On this design {first} and {second} are equally close to {reference}."


def em_section(args, platform: str, design: str, out_dir: str | None = None) -> dict:
    section = new_section(EM_TITLE, EM_LIMITS)
    supported = sorted(extract_em_segments.PLATFORMS)
    if platform not in supported:
        return unavailable(section, f"platform not supported: the electromigration tools are set up for "
                                    f"{' and '.join(supported)} only", [f"electromigration support for platform {platform}"])
    key = design_key(platform, design)
    folder = os.path.join(args.experiments_dir, "em", key)
    if not os.path.isdir(folder):
        if not getattr(args, "run_docker", False):
            return unavailable(section, "no electromigration analysis has been run for this design",
                               [f"electromigration folder {folder}"])
        folder = os.path.join(out_dir, "em_base")
        problem = run_em_with_docker(args, platform, design, out_dir, folder)
        if problem:
            return unavailable(section, problem)
    path = os.path.join(folder, "ranking.json")
    if not os.path.isfile(path):
        if not os.path.isfile(os.path.join(folder, "em.rpt")):
            return unavailable(section, "the electromigration folder holds no extracted currents", [f"file {path}"])
        section.update(status="partial", reason="the currents were extracted but not ranked yet")
        section["headline"] = "The currents were extracted but not ranked yet, so there is no finding here."
        section["limits"].insert(
            0, f"To rank them, run from flow/: python3 util/ml/congestion/reliability/em_ranking.py --dir {folder}")
        return section
    try:
        fill_em(section, args, platform, design, folder, path, out_dir)
    except KeyError as e:
        failed = new_section(EM_TITLE, EM_LIMITS)
        return unavailable(failed, f"the stored ranking lacks the field {e}", [f"field {e} in {path}"])
    return section


def run_em_with_docker(args, platform: str, design: str, out_dir: str, folder: str):
    """None when the extraction and ranking ran, else why they did not."""
    docker = shutil.which("docker")
    if not docker:
        return "Docker is not installed on this machine, so the electromigration analysis cannot be run"
    image = extract_em_segments.IMAGE
    problem = run_tool([docker, "image", "inspect", image], DOCKER_QUERY_TIMEOUT_S)
    if problem:
        return f"the Docker image {image} is not available on this machine (it is not downloaded here): {problem}"
    labels = data_file(args, design_key(platform, design), "thermal_labels")
    if not os.path.isfile(labels):
        return f"the temperature file {labels} needed by the analysis is missing"
    prepare_out_dir(out_dir)
    target = os.path.abspath(folder)
    extracted = False
    try:
        problem = run_reliability("extract_em_segments.py", ["--design", f"{platform}/{design}", "--out-dir", target])
        extracted = problem is None
    finally:
        if not extracted:
            stop_containers(docker, target)
    return problem or run_reliability("em_ranking.py", ["--dir", target])


def run_reliability(script: str, options: list):
    problem = run_tool([sys.executable, os.path.join(_HERE, "reliability", script), *options], EXTRACT_TIMEOUT_S)
    return f"{script} did not finish: {problem}" if problem else None


def fill_em(section, args, platform, design, folder, path, out_dir):
    result = em_core.read_json(path)
    run = result["design"]
    found = (run["name"], run.get("tag", "base"), run.get("net", "VDD"), run.get("supply", "design"),
             run.get("activity_scale", 1.0))
    if found != (f"{platform}/{design}", "base", "VDD", "design", 1.0):
        unavailable(section, "the stored ranking is not the as-designed run of the supply grid for this design",
                    [f"as-designed supply-grid ranking of {platform}/{design} in {path}"])
        return
    made = datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
    section["status"] = "shown"
    section["sources"].append(path)
    section["sentences"] += [
        "Electromigration is slow damage to metal caused by the current flowing through it. The ranking below orders "
        "pieces of the supply wiring by current density (current for each unit of metal cross-section); a via is a small "
        "vertical link between two metal layers.",
        f"The ranking was made on {made}, with {em_ranking._activity_text(result)}.",
    ]
    checks = result["checks"]
    section["tables"].append({
        "caption": "Checks recorded by the ranking tool",
        "header": ["Check", "Result"],
        "rows": [[CHECK_NAMES.get(c["id"], c["title"]), em_ranking._status(c)] for c in checks],
    })
    section["sentences"] += [f"Check \"{CHECK_NAMES.get(c['id'], c['title'])}\": {em_ranking._status(c)}." for c in checks
                             if c["id"] in ("A1a", "A2")]
    highest = []
    for kind, plural in (("wire", "wires"), ("via", "vias")):
        units = sorted((u for u in result["units"] if u["kind"] == kind), key=lambda u: u["rank"])[:TOP_N]
        if not units:
            section["sentences"].append(f"The ranking lists no {plural}.")
            continue
        top = f"{units[0]['j_ma_cm2']:.4g}"
        layers = dict.fromkeys(u["layer"] for u in result["units"]
                               if u["kind"] == kind and f"{u['j_ma_cm2']:.4g}" == top)
        highest.append(f"{top} on {plural} ({', '.join(layers)})")
        section["tables"].append({
            "caption": f"The {len(units)} most stressed {plural} (equal values are ties, in no meaningful order)",
            "header": ["Place", "Metal layer", "Position x, y (micrometres)",
                       "Current density (millions of amps per square cm)", "Current (milliamps)"],
            "rows": [[str(i), u["layer"], f"{u['x']:.2f}, {u['y']:.2f}", f"{u['j_ma_cm2']:.4g}", f"{u['current_a'] * 1000:.3g}"]
                     for i, u in enumerate(units, 1)],
        })
    if "limits" in result:
        section["headline"], section["limits"], background = limit_text(result)
        section["sentences"] += background
    else:
        section["headline"] = plain_em_headline(result, highest)
        section["sentences"].append("No current limits are applied here: the pieces are compared with each other only.")
        if balance_status(result) != "pass":
            section["limits"].append(balance_text(result))
    section["detail"] = [f"Text written by the ranking tool when it ran (file dated {made}). It uses the tool's own "
                         "labels and may be out of date.", *result["answers"]]
    section["links"] = em_links(args, platform, design, folder, out_dir or ".")


def balance_status(result: dict) -> str:
    balance = next((c for c in result["checks"] if c["id"] == "A2"), None)
    return "not recorded" if balance is None else em_ranking._status(balance)


def balance_text(result: dict) -> str:
    return f"{CHECK_NAMES['A2']} (balance check): {balance_status(result)}."


def plain_em_headline(result: dict, highest: list) -> str:
    if not highest:
        return "The ranking lists no wires or vias."
    status = balance_status(result)
    balance = "" if status == "pass" else f"; balance check: {status}"
    return (f"On this design, with {em_ranking._activity_text(result)}, the highest current density is "
            f"{' and '.join(highest)}, in millions of amps per square cm (a ranking within this design only; no current "
            f"limit is applied{balance}).")


def over_elsewhere(lim: dict) -> str:
    """The clause saying under which other readings something is over a limit, or "" when none is."""
    cases, partial = [], False
    hot = next((d for d in lim["derated"] or [] if d["n_over"]), None)
    if hot:
        cases.append(f"at {hot['t_c']:g} °C (an estimate)")
        partial = hot["n_over"] < hot["n_combinations"]
    if lim["per_array"] and lim["per_array"]["n_over"]:
        cases.append("if the via limit is meant per via group")
    if not cases:
        return ""
    return f"{', or '.join(cases)}, some {'can be' if partial else 'are'} over"


def limit_text(result: dict) -> tuple:
    """(headline, the visible caveats, background) of the comparison with the current limits."""
    lim = result["limits"]
    compared = sum(p["n_units"] for p in lim["per_layer"])
    over = sum(p["n_over"] for p in lim["per_layer"])
    at = f"{lim['temperature_c']:g} °C"
    if compared:
        finding = f"{over} of {compared} compared wires and vias are over the technology file's current limits at {at}"
    else:
        finding = f"no wire or via could be compared with the technology file's current limits at {at}"
    elsewhere = over_elsewhere(lim)
    if elsewhere:
        finding += f", {'and also' if over else 'but'} {elsewhere}"
    conditions = ["not every layer was compared"] if lim["not_compared"] else []
    conditions += [f"balance check: {balance_status(result)}", "not a manufacturing approval check"]
    headline = (f"On this design, with {em_ranking._activity_text(result)} and vias read per cut, {finding} "
                f"({'; '.join(conditions)}).")
    caveats = [EM_LIMITS[0], limit_readings(lim), limit_coverage(lim), limit_activity(result, compared)]
    background = ["A via is made of one or more small holes filled with metal, called cuts. Per cut: each hole is held "
                  "to the limit on its own. Per via group: all the holes at one spot share a single limit."]
    return headline, caveats, background


def limit_readings(lim: dict) -> str:
    library = lim["library_temperature_c"]
    cells = "an unidentified temperature" if library is None else f"{library:g} °C"
    text = [f"Temperature: the limits are for {lim['temperature_c']:g} °C only. The power figures come from the cell "
            f"library at {cells}."]
    if lim["derated"]:
        shown = "; ".join(
            f"at {d['t_c']:g} °C the highest use would be {d['lowest'] * 100:.0f}% to {d['highest'] * 100:.0f}% of the "
            f"limit, with something over it in {d['n_over']} of {d['n_combinations']} choices of the formula's settings"
            for d in lim["derated"])
        text.append("Hotter operation (an estimate, not part of the technology file, using Black's equation for how "
                    f"wear speeds up with heat): {shown}.")
        far = [f"{d['t_c']:g} °C" for d in lim["derated"] if d["t_c"] >= 125]
        if far:
            text.append(f"The {' and '.join(far)} figures are far outside the range where the estimate formula has "
                        "any support.")
    text.append(f"Vias are compared {lim['via_basis']}; in a real group the edge holes carry more.")
    array = lim["per_array"]
    if array:
        text.append("If the via limit is meant per via group, the number of vias over their limit would be "
                    f"{array['n_over']}, and the most used would be at {array['max_usage'] * 100:.3g}%.")
    return " ".join(text)


def limit_coverage(lim: dict) -> str:
    text = []
    skipped = [f"{n['layer']} {n['kind']}s ({n['reason']})" for n in lim["not_compared"]]
    if skipped:
        text.append(f"Not compared: {'; '.join(skipped)}.")
    if lim["undefined"]:
        text.append(f"{len(lim['undefined'])} wires or vias have no comparable limit.")
    text += [EM_LIMITS[2], "Also not checked: limits for alternating current, and signal wires."]
    return " ".join(text)


def limit_activity(result: dict, compared: int) -> str:
    lim = result["limits"]
    text = [EM_LIMITS[1], f"The loads use {em_ranking._activity_text(result)}."]
    if compared:
        worst = lim["top"][0]
        need = ("so it is already over its limit" if worst["usage"] > 1 else
                f"so current would need to rise {1 / worst['usage']:.3g} times for it to exceed its limit")
        text.append(f"The most heavily used piece (a {worst['kind']} on layer {worst['layer']}) carries "
                    f"{worst['usage'] * 100:.3g}% of its limit, {need}.")
        if worst["offset_match"]:
            text.append("The most heavily used via was matched to the tool's report by a fallback rule, because neither "
                        "end of the report row sits on it.")
    text.append(balance_text(result))
    return " ".join(text)


def variant_label(suffix: str):
    fixed = {"VSS": "ground grid instead of the supply grid", "nopin": "the design's own power pin removed",
             "quad": "supply points near the quarter centres"}
    if suffix in fixed:
        return fixed[suffix]
    match = re.fullmatch(r"act([0-9.]+)", suffix)
    if match:
        return f"switching activity at {match.group(1)} times the default"
    match = re.fullmatch(r"bumps([0-9.]+)s([0-9.]+)(?:_i(\d+))?", suffix)
    if match:
        pitch, size, interval = match.groups()
        extra = f", interval setting {interval}" if interval else ""
        return f"assumed supply bumps, spacing {pitch} micrometres, size {size}{extra}"
    return None


def em_links(args, platform, design, folder, out_dir) -> dict:
    root = os.path.join(args.experiments_dir, "em")
    key = design_key(platform, design)
    targets = [("Full report of this ranking",
                "where the stress is on the chip, the most stressed wires and vias, and the checks",
                os.path.join(folder, "report.html"))]
    other = 0
    for path in sorted(glob.glob(os.path.join(root, f"{key}_*", "report.html"))):
        label = variant_label(os.path.basename(os.path.dirname(path))[len(key) + 1:])
        if label is None:
            other += 1
            label = f"other variant {other}"
        targets.append((f"Variant: {label}", "the same kind of report for a run with this one thing changed", path))
    kinds = {"supply": "ways power enters", "activity": "switching activity levels", "bumps": "supply bump patterns",
             "bumps_i1": "supply bump patterns (interval setting 1)"}
    for path in sorted(glob.glob(os.path.join(root, f"compare_{design}_*", "compare.json"))):
        # compare folders are named by design only, so the platform has to be read from the file.
        if os.path.basename(os.path.normpath(em_core.read_json(path).get("reference", ""))) != key:
            continue
        folder_dir = os.path.dirname(path)
        kind = os.path.basename(folder_dir)[len(f"compare_{design}_"):]
        targets.append((f"Comparison of {kinds.get(kind, 'other settings')}",
                        "how the order of wires and vias changes between those runs",
                        os.path.join(folder_dir, "compare.html")))
    if platform == "nangate45":
        targets.append(("Overview page of the nangate45 designs", "several nangate45 circuits side by side",
                        os.path.join(root, "overview.html")))
    return {label: (os.path.relpath(path, out_dir), about) for label, about, path in targets if os.path.isfile(path)}


def minmax(arr: np.ndarray) -> np.ndarray:
    """The stretch the stored test applied before scoring (symmetric_eval.p1): a flat map becomes zeros."""
    arr = arr.astype(np.float64)
    low, high = arr.min(), arr.max()
    return (arr - low) / (high - low) if high > low else np.zeros_like(arr)


def irdrop_section(args, platform: str, design: str, out_dir: str | None = None) -> dict:
    section = new_section(IRDROP_TITLE, IRDROP_LIMITS)
    key = design_key(platform, design)
    features, labels = data_file(args, key, "features"), data_file(args, key, "irdrop_labels")
    missing = [f"file {p}" for p in (features, labels) if not os.path.isfile(p)]
    if missing:
        return unavailable(section, "this design has no stored features and IR-drop reference", missing)
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError as e:
        return unavailable(section, f"a needed Python package is missing: {e.name}", [f"Python package {e.name}"])
    with np.load(features) as f, np.load(labels) as t:
        cells = f["cell_density"].astype(np.float32)
        truth = t["irdrop_map"].astype(np.float32)
    section["status"] = "shown"
    section["sources"] += [features, labels]
    section["sentences"].append(
        "IR drop is how far the supply voltage falls between where power enters and the cells that use it. The first "
        "map is PDNSim's analysis of it.")
    section["images"]["PDNSim's voltage drop (the reference)"] = png(span01(truth))
    reference = " ".join(IRDROP_LIMITS[:2])
    score_caveats = []
    scored = irdrop_scores(section, args, key)
    if scored:
        width, stored_error, score_caveats = scored
        blur = minmax(gaussian_filter(cells, width))
        error = float(np.mean((blur - minmax(truth)) ** 2))
        caption = f"Simple comparison method, not a model: blur of where the cells are (width {width:g}"
        if np.isclose(error, stored_error, rtol=1e-4, atol=1e-9):
            caption += ", as scored below)"
            section["sentences"].insert(
                1, f"The blur is of where the cells are, not of how much power they use. Scoring the pictured blur again "
                f"gives {error * 1000:.1f}, the same as in the table.")
        else:
            caption += "; not the same score as in the table)"
            reference += (f" The pictured blur and the stored score differ: the picture scores {error * 1000:.1f} and "
                          f"the table holds {stored_error * 1000:.1f}.")
        section["images"][caption] = png(blur)
    else:
        section["headline"] = ("No stored test scores are shown for this design, so nothing here is compared with a "
                               "constant guess.")
        section["sentences"].append("No blur picture is shown, because its width is recorded with the stored scores.")
    model = irdrop_prediction(section, args, features, labels, out_dir)
    if scored:
        model += f" {IRDROP_LIMITS[2]}"
    section["limits"] = [*score_caveats, reference, model]
    return section


def irdrop_prediction(section, args, features, labels, out_dir) -> str:
    """Add the saved model's map when there is one; return what has to be said about it."""
    checkpoint = checkpoint_file(args, "irdrop_best.pt")
    if not os.path.isfile(checkpoint):
        return "No trained IR-drop model on this machine, so no model prediction is shown."
    if out_dir is None:
        return "A trained IR-drop model is on this machine; the demo subcommand shows its map."
    prepare_out_dir(out_dir)
    out = os.path.abspath(os.path.join(out_dir, "irdrop_pred.npz"))
    problem = run_tool([sys.executable, os.path.join(_HERE, "inference", "predict_irdrop.py"),
                        "--features", os.path.abspath(features), "--irdrop-features", os.path.abspath(labels),
                        "--checkpoint", os.path.abspath(checkpoint), "--out", out], INFERENCE_TIMEOUT_S)
    if problem:
        section.update(status="partial", reason=f"the trained IR-drop model could not be run: {problem}")
        return "The saved IR-drop model could not be run, so no model prediction is shown."
    with np.load(out) as p:
        section["images"]["Saved IR-drop model's map"] = png(np.clip(p["irdrop_pred_norm"], 0, 1))
    section["sources"].append(checkpoint)
    return "The saved model's map is shown without a score; it has no recorded training split here."


def constant_finding(errors: dict, constant: float) -> str:
    """errors maps a network's short name to its error score."""
    closer = [name for name, value in errors.items() if value < constant]
    if len(closer) == len(errors):
        return "both networks are closer to PDNSim than a constant guess"
    if closer:
        return f"only the {' and the '.join(closer)} is closer to PDNSim than a constant guess"
    if all(value > constant for value in errors.values()):
        return "a constant guess (the same value everywhere) is closer to PDNSim than either network"
    return "neither network is closer to PDNSim than a constant guess"


def irdrop_headline(stretched: dict, raw: dict, constant: float) -> str:
    short = {arch: name.split(" (")[0] for arch, name in NETWORKS}
    first, second = (constant_finding({short[a]: scores[a] for a in short}, constant) for scores in (stretched, raw))
    if first == second:
        finding = f"{first}, with or without stretching the network maps"
    else:
        finding = f"{first} when the network maps are stretched as in the test, but {second} without stretching"
    return (f"In the stored scores for this design, {finding} (constant guess error {constant * 1000:.1f}, lower is "
            "closer; networks trained with this circuit family left out).")


def irdrop_scores(section, args, key):
    """Add the stored scores; return (blur width, blur score, caveats) for this design, or None when unreadable."""
    path = os.path.join(args.experiments_dir, "symmetric_eval.json")
    if not os.path.isfile(path):
        section.update(status="partial", reason="the stored test scores are missing")
        section["sentences"].append("No stored test scores were found on this machine.")
        return None
    with open(path) as f:
        stored = json.load(f)
    try:
        stretched, raw, count, fold = {}, {}, {}, None
        for arch, _ in NETWORKS:
            runs = [r for r in stored["runs"]
                    if r["track"] == "irdrop" and r["arch"] == arch and r["frac"] == 1.0 and key in r["designs"]]
            if not runs:
                section.update(status="partial", reason="the stored test runs do not include this design")
                section["sentences"].append("The stored test runs do not include this design, so it has no scores.")
                return None
            stretched[arch] = float(np.mean([r["designs"][key]["P1"]["heldout_mse"] for r in runs]))
            raw[arch] = float(np.mean([r["designs"][key]["P0"]["heldout_mse"] for r in runs]))
            count[arch], fold = len(runs), runs[0]["fold"]
        blur = stored["baselines"]["irdrop"]["blur_sel|P1"][key]["heldout_mse"]
        constant = stored["baselines"]["irdrop"]["const_mean|P0"][key]["heldout_mse"]
        width = stored["baseline_sigmas"]["irdrop"]["blur_sel|P1"][fold]
        overall = irdrop_overall(stored["analysis"])
    except KeyError as e:
        section.update(status="partial", reason=f"the stored test scores lack the field {e}")
        section["sentences"].append(f"The stored test scores lack the field {e}, so they are not shown.")
        return None
    section["sources"].append(path)
    section["headline"] = irdrop_headline(stretched, raw, constant)
    rows = [[f"{name}, average of {count[arch]} training runs", f"{stretched[arch] * 1000:.1f}", f"{raw[arch] * 1000:.1f}"]
            for arch, name in NETWORKS]
    rows += [["Blur of where the cells are", f"{blur * 1000:.1f}", "-"],
             ["The same constant value everywhere", f"{constant * 1000:.1f}", "-"]]
    raised = sum(stretched[a] > raw[a] for a, _ in NETWORKS)
    effect = f"on this design stretching raised the error of {raised} of {len(NETWORKS)} network types"
    notes = ["In the first score column the network and blur maps were stretched to run from 0 to 1 before scoring; "
             "the constant guess was not. The second column scores the network maps without stretching."]
    stretch = f"The test stretched the network and blur maps but not the constant guess, and {effect}"
    quoted = stretch_note(section, args)
    notes += quoted
    if quoted:
        stretch += f"; the stored report of the test says \"{STRETCH_QUOTE.rstrip('.')}\" (P1 is the stretched scoring)"
    section["tables"].append({
        "caption": "This design, with its whole circuit family left out of training (error score: lower is closer to PDNSim)",
        "header": ["Method", "Error score as compared in the test", "Networks without stretching"], "rows": rows,
        "notes": notes,
    })
    scores = [(stretched[a], f"the {name.split(' (')[0]}") for a, name in NETWORKS]
    scores += [(blur, "the blur"), (constant, "the constant guess")]
    section["sentences"].append(
        "The error score is the average squared difference from PDNSim times 1,000. Closest first on this design, as "
        "compared in the test: " + ", ".join(f"{name} {value * 1000:.1f}" for value, name in sorted(scores)) + ".")
    section["sentences"] += overall[1:]
    return width, blur, [overall[0], f"{stretch}."]


def stretch_note(section, args) -> list:
    path = os.path.join(args.experiments_dir, "symmetric_eval_report.html")
    reason = "per-design rescaling (P1) raises the median error of both networks"
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        summary = html.unescape(f.read())
    if STRETCH_QUOTE not in summary or reason not in summary:
        return []
    section["sources"].append(path)
    return ["The stored report of the test records that stretching raises the middle error of both networks over all "
            f"designs, and says: \"{STRETCH_QUOTE}\" (P1 is its name for the stretched scoring.)"]


def irdrop_overall(analysis: dict) -> list:
    networks = [arch for arch, _ in NETWORKS]
    versus_blur = {c["label"]: c for c in analysis["S2"]["irdrop"]["main"]}
    versus_constant = {c["label"]: c for c in analysis["S3"]["comparisons"]}
    blur = [versus_blur[f"{a} P1 vs blur_sel|P1"] for a in networks]
    constant = {pp: [versus_constant[f"{a} {pp} vs const_mean"] for a in networks] for pp in ("P1", "P0")}
    beats_blur = sum(c["verdict"] == "Better" for c in blur)
    beats_constant = sum(any(constant[pp][i]["verdict"] == "Better" for pp in constant) for i in range(len(networks)))
    if not beats_blur and not beats_constant:
        first = "No model clearly beats a blur, and none is shown to beat a constant guess."
    else:
        first = (f"{beats_blur} of {len(networks)} network types were clearly better than a blur and {beats_constant} "
                 f"of {len(networks)} clearly better than a constant guess.")
    sentences = [f"Across {blur[0]['n']} designs, by the test rule set in advance: {first}"]
    for pp, how in (("P1", "With the network maps stretched but the constant guess not, as the test compared them"), ("P0", "Without stretching")):
        sentences.append(f"{how}, {constant_outcome(constant[pp])}")
    return sentences


def constant_outcome(comparisons: list) -> str:
    wins = [c["wins"] for c in comparisons]
    total = comparisons[0]["n"]
    only = "only " if max(wins) < total / 3 else ""
    text = (f"the two network types had lower error than the constant guess on {only}"
            f"{' and '.join(str(w) for w in wins)} of {total} designs")
    recorded = {c["verdict"] for c in comparisons}
    waived = {c.get("verdict_rank_waived") or c["verdict"] for c in comparisons}
    if recorded == waived == {"Indistinguishable"}:
        return f"{text}; the stored analysis finds no clear difference."
    if recorded == {"Indistinguishable"} and waived == {"Worse"}:
        return (f"{text}. The rule as set in advance records no clear difference, but it also asks about the order of "
                "places on the map, which a constant guess does not have; with that requirement set aside, the stored "
                "analysis finds both networks worse than the constant guess.")
    names = {"Better": "better", "Worse": "worse", "Indistinguishable": "no clear difference"}
    each = "; ".join(
        f"{name.split(' (')[0]}: {names.get(c['verdict'], c['verdict'])} (with the map-order requirement set aside: "
        f"{names.get(c.get('verdict_rank_waived') or c['verdict'])})" for (_, name), c in zip(NETWORKS, comparisons))
    return f"{text}. Stored results: {each}."


def thermal_section(args, platform: str, design: str, out_dir: str | None = None) -> dict:
    section = new_section(THERMAL_TITLE, THERMAL_LIMITS)
    key = design_key(platform, design)
    features, labels = data_file(args, key, "features"), data_file(args, key, "thermal_labels")
    if not os.path.isfile(features):
        return unavailable(section, "this design has no stored features", [f"file {features}"])
    checkpoint = checkpoint_file(args, "thermal_best.pt")
    if not os.path.isfile(checkpoint):
        return unavailable(section, "there is no saved heat model on this machine", [f"file {checkpoint}"])
    try:
        import torch
        import compare_thermal_report as report
    except ImportError as e:
        return unavailable(section, f"a needed Python package is missing: {e.name}", [f"Python package {e.name}"])
    if not os.path.isfile(labels):
        return thermal_unscored(section, report, features, labels, checkpoint, out_dir)
    try:
        fill_thermal(section, args, report, torch, key, checkpoint)
    except (Exception, SystemExit) as e:  # predict_all loads every design, so any of them can break this
        failed = new_section(THERMAL_TITLE, THERMAL_LIMITS)
        return unavailable(failed, f"the heat comparison could not be run: {type(e).__name__}: {e}")
    return section


def thermal_unscored(section, report, features, labels, checkpoint, out_dir):
    section.update(status="partial", reason="this design has no HotSpot reference, so nothing can be scored")
    section["missing"] = [f"file {labels}"]
    section["sources"] += [features, checkpoint]
    section["headline"] = "There is no HotSpot heat reference for this design, so no heat map here is scored."
    if out_dir is None:
        section["sentences"].append("The demo subcommand shows the saved model's unscored map.")
        return section
    prepare_out_dir(out_dir)
    out = os.path.abspath(os.path.join(out_dir, "thermal_default_pred.npz"))
    problem = run_tool([sys.executable, os.path.join(_HERE, "inference", "predict_thermal.py"),
                        "--features", os.path.abspath(features), "--checkpoint", os.path.abspath(checkpoint),
                        "--out", out], INFERENCE_TIMEOUT_S)
    if problem:
        return unavailable(section, f"no HotSpot reference, and the saved model could not be run: {problem}",
                           [f"file {labels}"])
    with np.load(out) as p:
        section["images"]["Saved model's map (not scored)"] = report.png(report.rescale(p["thermal_pred_norm"]))
    return section


def blur_keys(report, split, key, keys):
    """(designs to choose the blur width on, how they were chosen)."""
    if split and set(split["train_keys"]) <= set(keys):
        return split["train_keys"], "chosen on the designs used to train the power-map model"
    others = [k for k in keys if report.circuit(k) != report.circuit(key)]
    return others, "chosen on designs of other circuits, because no usable training record was found"


def fill_thermal(section, args, report, torch, key, checkpoint):
    from scipy.ndimage import gaussian_filter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved, truths, features, _ = report.predict_all(checkpoint, args.data_dir, device)
    truth = truths[key]
    maps = {"saved model": report.rescale(saved[key])}
    section["status"] = "shown"
    section["sources"] += [features[key], data_file(args, key, "thermal_labels"), checkpoint]
    section["images"]["HotSpot simulation (the reference)"] = report.png(truth)

    power_checkpoint = checkpoint_file(args, os.path.join("power", "thermal_best.pt"))
    split = None
    if os.path.isfile(power_checkpoint + ".json"):
        with open(power_checkpoint + ".json") as f:
            split = json.load(f)

    estimates = {}
    for k, path in features.items():
        estimate = report.power_path(path)
        if os.path.isfile(estimate):
            estimates[k] = report.load_power_estimate(estimate)
    width, how, blur_note = None, "", None
    if key not in estimates:
        blur_note = "This design has no power estimate, so no blur of the power map is shown."
    else:
        train, how = blur_keys(report, split, key, list(estimates))
        if train:
            width = report.choose_blur(estimates, truths, train)
            maps["blur"] = report.rescale(gaussian_filter(estimates[key], width))
            section["sources"].append(report.power_path(features[key]))
        else:
            blur_note = "No other circuit is available to choose a blur width, so no blur is shown."

    power_note = None
    if not os.path.isfile(power_checkpoint):
        power_note = "No model that also gets the power map is on this machine."
    else:
        try:
            with_power, _, _, info = report.predict_all(power_checkpoint, args.data_dir, device)
            if info["inputs"] != "power":
                power_note = "The second model file is not a power-map model, so it is not shown."
            else:
                maps["power model"] = report.rescale(with_power[key])
                section["sources"].append(power_checkpoint)
        except (Exception, SystemExit) as e:  # it needs a power estimate for every design
            power_note = f"The power-map model could not be run: {type(e).__name__}: {e}"

    errors = {name: report.error(m, truth) for name, m in maps.items()}
    group = next((g for g in GROUP_CAPTION if split and key in split[f"{g}_keys"]), None)
    captions = {"saved model": "Saved model (no power map)", "blur": "Blur of the power map (no neural network)",
                "power model": f"Model that also gets the power map ({GROUP_CAPTION.get(group, NO_RECORD)})"}
    for name, m in maps.items():
        section["images"][f"{captions[name]}: error {errors[name] * 1000:.1f}"] = report.png(m)
    section["sentences"].append(
        "The error score is the average squared difference from the HotSpot simulation times 1,000, after each map is "
        "stretched to run from its own coolest to its own hottest point. Lower is closer.")
    section["sentences"].append(f"On this design the saved model's error score is {errors['saved model'] * 1000:.1f}.")
    blur_caveats = [THERMAL_LIMITS[2]]
    if "blur" in maps:
        section["sentences"].append(
            f"A plain blur of the estimated power map, using no neural network (blur width {width:g} map cells, {how}), "
            f"scores {errors['blur'] * 1000:.1f}.")
        chosen_on = ""
        if key in train:
            chosen_on = "this design helped choose the blur width, so this is not a test of the blur"
            blur_caveats.append("This design was among those used to choose the blur width, so the blur's score here is "
                                "not a test either.")
        elif report.circuit(key) in {report.circuit(k) for k in train}:
            chosen_on = "the same circuit built another way helped choose the blur width"
            blur_caveats.append("The same circuit built another way was among the designs used to choose the blur width.")
        section["headline"] = thermal_headline(errors["blur"], errors["saved model"], chosen_on)
        lower = sum(
            report.error(report.rescale(gaussian_filter(estimates[k], width)), truths[k])
            < report.error(report.rescale(saved[k]), truths[k]) for k in estimates)
        # visible, not folded: without it the headline reads as a one-design result
        plain = sum(k.startswith("ihp-") for k in estimates)
        blur_caveats.insert(0, f"This is not only this design: the blur has lower error than the saved model on {lower} of "
                               f"{len(estimates)} designs" + (f" ({plain} of them, on ihp-sg13g2, have a power estimate "
                               f"without cell-type weighting)." if plain else "."))
        if key.startswith("ihp-"):
            blur_caveats.insert(0, "This design's power estimate and reference heat map are not weighted by cell type "
                                   "(its cell names were not recognised), unlike most designs.")
    else:
        section.update(status="partial", reason="no blur comparison")
        section["headline"] = (
            f"On this design the saved model's error score against HotSpot is {errors['saved model'] * 1000:.1f}, with no "
            "blur to compare it with (lower is closer; the saved model has no training record).")
        blur_caveats.append(blur_note)
    section["limits"] = [" ".join(THERMAL_LIMITS[:2]), " ".join(blur_caveats)]
    if "power model" in maps:
        section["limits"] += [
            f"The model that also gets the power map scores {errors['power model'] * 1000:.1f}: "
            f"{GROUP_CAPTION.get(group, NO_RECORD)}.",
            family_sentence(section, args, report.circuit(key)),
        ]
    else:
        section.update(status="partial", reason="no power-map model comparison")
        section["limits"].append(power_note)


def thermal_headline(blur_error: float, saved_error: float, chosen_on: str) -> str:
    finding = comparison_text("a plain blur of the power map", blur_error, "the saved model", saved_error, "HotSpot")
    qualifiers = ["lower is closer", "HotSpot is fed the same power map as the blur"]
    if chosen_on:
        qualifiers.append(chosen_on)
    if saved_error <= blur_error:
        qualifiers.append("the saved model has no training record")
    return (f"{finding[:-1]} (error {blur_error * 1000:.1f} for the blur, {saved_error * 1000:.1f} for the saved model; "
            f"{'; '.join(qualifiers)}).")


def family_sentence(section, args, family) -> str:
    path = os.path.join(args.experiments_dir, "family_holdout.json")
    if not os.path.isfile(path):
        return "No stored test with whole circuit families left out was found."
    with open(path) as f:
        stored = json.load(f)
    try:
        analysis = stored["analysis"]
        decision = analysis["decision"]
        count, medians = analysis["per_family"][family]
        total, overall = analysis["table"]["All designs"][:2]
        family_text = (f"{medians['net'] * 1000:.1f} for the network and {medians['blur'] * 1000:.1f} for the blur")
        overall_text = (f"{overall['net'] * 1000:.1f} for the network and {overall['blur'] * 1000:.1f} for the blur")
    except KeyError as e:
        return f"The stored family test lacks the field {e}, so it is not shown."
    outcome = {
        "DO NOT make it the default": "did not pass the rule set in advance for making it the default",
        "MAKE IT THE DEFAULT CANDIDATE": "passed the rule set in advance for considering it as the default",
    }.get(decision, f"has the recorded decision: {decision}")
    section["sources"].append(path)
    return (
        "In a separate test, networks of this kind were retrained with a whole circuit family left out each time. For "
        f"this design's family ({family}, {count} designs) the middle error score was {family_text}; over all {total} "
        f"designs it was {overall_text}. That network {outcome}.")


BUILDERS = {"thermal": thermal_section, "irdrop": irdrop_section, "em": em_section}


def section_text(section: dict) -> str:
    lines = [section["title"], f"status: {section['status']}"]
    if section["reason"]:
        lines.append(f"reason: {section['reason']}")
    if section["headline"]:
        lines.append(section["headline"])
    lines.append("Read this with it")
    lines += [f"  - {item}" for item in section["limits"]]
    lines += section["sentences"]
    for table in section["tables"]:
        lines.append(table["caption"])
        lines.append("  " + " | ".join(table["header"]))
        lines += ["  " + " | ".join(row) for row in table["rows"]]
        lines += table.get("notes", [])
    return "\n".join(lines)


def missing_lines(sections: list) -> list:
    return [f"{s['title']}: missing {item}" for s in sections for item in s["missing"]]


CSS = """
body{background:#fff;color:#111;font:20px/1.55 system-ui,sans-serif;max-width:70rem;margin:0 auto;padding:1.5rem 1.5rem 3rem}
h1{font-size:2rem;line-height:1.25}h2{font-size:1.5rem;margin:2.2rem 0 .5rem;border-top:3px solid #222;padding-top:1rem}
.badge{font-size:.9rem;font-weight:700;border:2px solid;border-radius:1rem;padding:.1rem .7rem;margin-left:.6rem;white-space:nowrap}
.shown{color:#0b5d1e}.partial{color:#7a4b00}.unavailable{color:#8b1a1a}
.headline{font-size:1.15rem}code{font-size:.85em;background:#eee;padding:0 .25rem;overflow-wrap:anywhere}
.not,.summary{border:2px solid #444;border-radius:10px;padding:.4rem 1.2rem;margin:1rem 0;background:#f6f5f2}
.maps{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));gap:1rem}
figure{margin:0}figure img{width:100%;max-width:24rem;image-rendering:pixelated}figcaption{font-size:.95rem;line-height:1.35}
.scale{height:1rem;width:22rem;max-width:100%;border-radius:3px;background:linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)}
.ends{display:flex;justify-content:space-between;width:22rem;max-width:100%;font-size:.9rem}
.wide{overflow-x:auto}table{border-collapse:collapse;margin:.5rem 0 1rem;font-size:.95rem}
caption{text-align:left;font-weight:700;padding:.3rem 0}th,td{border:1px solid #999;padding:.25rem .6rem;text-align:left;vertical-align:top}
summary{cursor:pointer;font-weight:700}.sources{font-size:.8rem;overflow-wrap:anywhere}
"""


def serve_command(platform: str, design: str) -> str:
    return f"python3 util/ml/congestion/research.py serve --design {platform}/{design}"


def link_hint(command: str) -> str:
    return f"If a link does not open, run `{command}` and use the address it prints."


def links_html(links: dict, command: str) -> str:
    esc = html.escape
    before, quoted, after = link_hint(command).split("`")
    items = "".join(f"<li><a href='{esc(href)}'>{esc(label)}</a>: {esc(about)}.</li>"
                    for label, (href, about) in links.items())
    return (f"<h3>Longer reports on this computer</h3><p>{esc(before)}<code>{esc(quoted)}</code>{esc(after)}</p>"
            f"<ul>{items}</ul>")


def section_html(section: dict, command: str) -> str:
    esc = html.escape
    status = section["status"]
    badge = "unavailable" if status == "not available" else status
    parts = [f"<section><h2>{esc(section['title'])}<span class='badge {badge}'>{esc(status)}</span></h2>"]
    if section["reason"]:
        parts.append(f"<p><strong>Why: {esc(section['reason'])}.</strong></p>")
    if section["headline"]:
        parts.append(f"<p class='headline'><strong>{esc(section['headline'])}</strong></p>")
    if section["images"]:
        figures = "".join(
            f"<figure><img alt='{esc(name)}' src='data:image/png;base64,{data}'><figcaption>{esc(name)}</figcaption></figure>"
            for name, data in section["images"].items())
        parts.append(f"<div class='maps'>{figures}</div><p>Colour scale for all maps (each map is stretched on its "
                     "own):</p><div class='scale'></div><div class='ends'><span>lowest</span><span>highest</span></div>")
    for table in section["tables"]:
        head = "".join(f"<th>{esc(h)}</th>" for h in table["header"])
        rows = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in table["rows"])
        parts.append(f"<div class='wide'><table><caption>{esc(table['caption'])}</caption><tr>{head}</tr>{rows}</table></div>")
    parts.append("<p><strong>Read this with it</strong></p><ul>"
                 + "".join(f"<li>{esc(t)}</li>" for t in section["limits"]) + "</ul>")
    background = section["sentences"] + [n for t in section["tables"] for n in t.get("notes", [])] + section["detail"]
    if background:
        body = "".join(f"<p>{esc(t)}</p>" for t in background)
        parts.append(f"<details><summary>More detail</summary>{body}</details>")
    if section["links"]:
        parts.append(links_html(section["links"], command))
    parts.append("</section>")
    return "".join(parts)


def summary_html(sections: list) -> str:
    esc = html.escape
    lines = "".join(
        f"<li><strong>{esc(s['title'])}:</strong> {esc(s['headline'] or s['status'] + ': ' + s['reason'] + '.')}</li>"
        for s in sections)
    return f"<div class='summary'><p><strong>In short</strong></p><ul>{lines}</ul></div>"


def build_page(platform: str, design: str, sections: list) -> str:
    esc = html.escape
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    sources = dict.fromkeys(p for s in sections for p in s["sources"])
    rows = "".join(
        f"<li>{esc(p)} (last changed {datetime.datetime.fromtimestamp(os.path.getmtime(p)):%Y-%m-%d %H:%M})</li>"
        for p in sources)
    return "".join([
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{esc(platform)}/{esc(design)}: heat, voltage drop and wiring wear</title><style>{CSS}</style></head><body>",
        f"<h1>Heat, voltage drop and wiring wear: circuit {esc(design)} on chip technology {esc(platform)}</h1>",
        f"<p>Page made {now} from results stored on this machine.</p>",
        "<div class='not'><p><strong>What this is not</strong></p><ul>",
        "".join(f"<li>{esc(t)}</li>" for t in NOT_THIS),
        "</ul></div>",
        summary_html(sections),
        "".join(section_html(s, serve_command(platform, design)) for s in sections),
        f"<h2>Data sources</h2><ul class='sources'>{rows}</ul></body></html>",
    ])


def served_file(root: str, url_path: str):
    """The file under root that a request path names, or None when it names nothing inside root."""
    relative = urllib.parse.unquote(urllib.parse.urlsplit(url_path).path).lstrip("/")
    if "\0" in relative:
        return None
    root = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.isdir(path):
        path = os.path.realpath(os.path.join(path, "index.html"))
    inside = os.path.commonpath([root, path]) == root
    return path if inside and os.path.isfile(path) else None


def make_server(root: str, port: int) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        # Only do_GET exists, so every other method is answered with "not implemented".
        def do_GET(self):
            path = served_file(root, self.path)
            if path is None:
                self.send_error(404)
                return
            with open(path, "rb") as f:
                self.send_response(200)
                kind = mimetypes.guess_type(path)[0] or "text/plain"
                self.send_header("Content-Type", f"{kind}; charset=utf-8" if kind.startswith("text/") else kind)
                self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(f, self.wfile)

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def open_server(root: str, port):
    if port is not None:
        return make_server(root, port)
    try:
        return make_server(root, DEFAULT_PORT)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        return make_server(root, 0)


def run_serve(args) -> int:
    if args.design:
        platform, design = parse_design(args.design)
        pages = [os.path.join(args.experiments_dir, "demo", f"{platform}_{design}", "index.html")]
        if not os.path.isfile(pages[0]):
            print(f"No demo page at {pages[0]}. Run first: "
                  f"python3 util/ml/congestion/research.py demo --design {args.design}")
            return 2
    else:
        pages = sorted(glob.glob(os.path.join(args.experiments_dir, "demo", "*", "index.html")))
        if not pages:
            print("No demo page yet. Run first: python3 util/ml/congestion/research.py demo --design platform/design")
            return 2
    with open_server(args.experiments_dir, args.port) as server:
        for page in pages:
            print(f"Open http://127.0.0.1:{server.server_address[1]}/{os.path.relpath(page, args.experiments_dir)}")
        print("Only this machine can reach it. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")
    return 0


def run_demo(args, platform: str, design: str) -> int:
    out_dir = args.out_dir or os.path.join(args.experiments_dir, "demo", f"{platform}_{design}")
    check_out_dir(out_dir)
    sections = [build(args, platform, design, out_dir) for build in BUILDERS.values()]
    if all(s["status"] == "not available" for s in sections):
        print("\n".join(missing_lines(sections)))
        return 2
    prepare_out_dir(out_dir)
    page = os.path.join(out_dir, "index.html")
    with open(page, "w") as f:
        f.write(build_page(platform, design, sections))
    for s in sections:
        print(f"{s['title']}: {s['status']}" + (f" ({s['reason']})" if s["reason"] else ""))
    print(f"Page -> {page}")
    print(link_hint(serve_command(platform, design)))
    return 0


def docker_state() -> tuple:
    docker = shutil.which("docker")
    if not docker:
        return "no", "no"
    problem = run_tool([docker, "image", "inspect", extract_em_segments.IMAGE], DOCKER_QUERY_TIMEOUT_S)
    return "yes", "yes" if problem is None else f"no ({problem})"


def run_list(args) -> int:
    keys = {os.path.basename(p)[:-len("_features.npz")]
            for p in glob.glob(os.path.join(args.data_dir, "*_base_features.npz"))}
    keys |= {os.path.basename(p) for p in glob.glob(os.path.join(args.experiments_dir, "em", "*_base"))
             if os.path.isdir(p)}
    header = ["platform/design", "features", "thermal label", "power estimate", "IR-drop label", "EM ranking",
              "routed 6_final.odb"]
    rows = []
    for key in sorted(keys):
        platform, _, design = key.removesuffix("_base").partition("_")
        paths = [data_file(args, key, kind)
                 for kind in ("features", "thermal_labels", "power_estimate", "irdrop_labels")]
        paths.append(os.path.join(args.experiments_dir, "em", key, "ranking.json"))
        paths.append(os.path.join(args.results_dir, platform, design, "base", "6_final.odb"))
        rows.append([f"{platform}/{design}", *("yes" if os.path.isfile(p) else "-" for p in paths)])
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    if not rows:
        print("(no designs found)")
    print()
    for name in ("thermal_best.pt", os.path.join("power", "thermal_best.pt"), "irdrop_best.pt"):
        print(f"checkpoint {name}: {'present' if os.path.isfile(checkpoint_file(args, name)) else 'missing'}")
    installed, image = docker_state()
    print(f"docker installed: {installed}")
    print(f"image {extract_em_segments.IMAGE} present locally: {image}")
    return 0


def parse_args(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=f"{DEFAULT_BASE}/data")
    common.add_argument("--experiments-dir", default=f"{DEFAULT_BASE}/experiments")
    common.add_argument("--checkpoints-dir", default=f"{DEFAULT_BASE}/checkpoints")
    common.add_argument("--results-dir", default="results")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", parents=[common], help="what is available for each design")
    for name in (*BUILDERS, "demo"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--design", required=True, help="platform/design, e.g. nangate45/gcd")
        if name == "demo":
            p.add_argument("--out-dir", default=None, help="default <experiments-dir>/demo/<platform>_<design>")
            p.add_argument("--run-docker", action="store_true",
                           help="run the electromigration analysis in Docker when none is stored")
    p = sub.add_parser("serve", parents=[common], help="show the demo page and its links to this machine's browser")
    p.add_argument("--design", help="platform/design whose demo page address to print")
    p.add_argument("--port", type=int, default=None, help=f"default {DEFAULT_PORT}, or a free port when that is taken")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "list":
        return run_list(args)
    if args.command == "serve":
        return run_serve(args)
    platform, design = parse_design(args.design)
    if args.command == "demo":
        return run_demo(args, platform, design)
    section = BUILDERS[args.command](args, platform, design)
    print(section_text(section))
    if section["status"] == "not available":
        print("\n".join(missing_lines([section])))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
