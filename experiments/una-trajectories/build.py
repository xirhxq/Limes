"""Build an isolated instrumented copy of the film exporter from one Git object."""

import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

PIN = "fe7330f266ddaae23aa46f1fdc9677488d970d37"
# Same five input fingerprints as film/una/rebuild.py, independent of local edits.
REFERENCE = {
    "narrow_passage": "337a983153296d02221cebdd7ed63c84011bc2b8cff281836e0cced2e7e415f0",
    "unknown_maze": "56d7c46260259bdcf9fd5701eb5a90244517c29836d7646609533cddcb3314c2",
    "grand_choreography": "1a31069036dd0c2d84f5692f4af9ada1bc51cce6c82127544d5f172537dc4f3a",
    "crossing_14": "911289be44ed1d1308fa8fee6db85e4af2400f790309ea20f51bde3347ddc8da",
    "dropout_join": "dc4757ef8866075f4c8d9be8bb94b17bf10dc1bd00924ec41be46a2dea0b2364",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instrument(source):
    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"导出器版本不匹配，找不到预期位置 {old!r}")
        source = source.replace(old, new)

    replace("namespace {", '#include "response.hpp"\nnamespace {')
    main = "int main(int argc, char** argv) {"
    replace(main, main + "\n    study::configure(argc, argv);")
    replace(
        "const hg::Scenario& sc,\n    const std::string& out_path,",
        "hg::Scenario sc,\n    const std::string& out_path,",
    )
    for start in ("hg::Grid3D grid(sc.lo", "sc.T = 26.0;"):
        replace(start, "study::perturb(sc);\n    study::Audit audit;\n    " + start)
    replace(
        "hg::compute_nom_vec(grid, grad_buf, 0.0, p_act[i], v_act[i], vf, amg, L_dom, false, sv)",
        "study::nominal(grid, grad_buf, phi_buf, p_act[i], v_act[i], vf, amg, L_dom, sv, int(idx_g.size()))",
    )
    replace(
        "hg::compute_nom_vec(belief_grid, grad_buf, 0.0, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv)",
        "study::nominal(belief_grid, grad_buf, phi_buf, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, sv, N)",
    )
    for stride, args in (("stride", "p_act, v_act"), ("2", "pos, vel")):
        record = f"if (k % {stride} == 0 || k == n_steps) {{"
        replace(
            record, f"audit.sample({args}, sr, sc, edges, local_cons, k, n_steps);\n        " + record
        )
    replace(
        "std::ofstream ofs(out_path);", "audit.write(out_path, sc);\n    std::ofstream ofs(out_path);", 2
    )
    # Retain the exact scene arguments, slice settings and export strides.
    for name in ("ergodic_search", "persistent_patrol", "heterogeneous_dual", "herding_3d"):
        replace("export_scenario(hg::make_" + name + "(", "// export_scenario(hg::make_" + name + "(")
    return source


def build(root, work, jobs):
    archive = work / "pinned.tar"
    with archive.open("xb") as stream:
        subprocess.run(
            ["git", "-C", root, "archive", "--format=tar", PIN, "cpp"], check=True, stdout=stream
        )
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    src = work / "cpp" / "src"
    shutil.copyfile(Path(__file__).with_name("response.hpp"), src / "response.hpp")
    file = src / "hg_film_export.cpp"
    file.write_text(instrument(file.read_text()))
    binary = work / "engine"
    for command in [
        ["cmake", "-S", work / "cpp", "-B", binary, "-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", binary, "--target", "hg_film_export", "--parallel", str(jobs)],
    ]:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return binary / "hg_film_export"
