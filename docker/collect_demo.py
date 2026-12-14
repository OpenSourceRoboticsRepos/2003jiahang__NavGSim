"""Run NavGSim's planner-driven data collection (run.py --run-type collect_data) headless.

The two pieces eval/nonlearning_agents_smooth.py leaves to the user (coordinate conversion,
llava import) come from navgsim_compat.py. It calls run.py's run_exp("collect_data", ...) and summarises the saved episodes.

Usage: python collect_demo.py <scene_dir> <config_dir> <output_dir> [episodes]
"""
import glob
import json
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    scene, cfg, out = (os.path.abspath(a) for a in sys.argv[1:4])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from navgsim_compat import load_navgsim_eval  # pylint: disable=import-outside-toplevel
    nav = load_navgsim_eval()
    # The episode logic uses fixed radii in world units (near goal: distance < 5, success: < 8),
    # tuned for the authors' (unreleased) scene. In a ~10 m house that ends every episode at the
    # start, so distances seen by the episode logic are multiplied by NAVGSIM_DIST_SCALE
    # (default 5: near < 1.0 m, success < 1.6 m). Reported distances below are unscaled.
    scale = float(os.environ.get("NAVGSIM_DIST_SCALE", "5"))
    true_distance = nav.distance
    nav.distance = lambda a, b: scale * true_distance(a, b)

    os.makedirs(out, exist_ok=True)
    os.chdir(out)  # the agent writes render_result/ relative to the working directory
    run = runpy.run_path(os.path.join(ROOT, "run.py"))
    run["run_exp"]("collect_data", 0, output_dir=out, map_path=os.path.join(cfg, "slice_map.png"),
                   slice_path=os.path.join(cfg, "slice_map_meta.json"),
                   location_path=os.path.join(cfg, "location.json"), render_source_path=scene,
                   num_episodes=episodes)

    ok = 0
    eps = sorted(glob.glob(os.path.join(out, "collect_data", "[0-9]*")))
    for ep in eps:
        with open(os.path.join(ep, "simutor_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        with open(os.path.join(ep, "location_info.json"), encoding="utf-8") as f:
            loc = json.load(f)
        n_img = len(glob.glob(os.path.join(ep, "image", "*.png")))
        path_len = sum(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(loc, loc[1:]))
        with open(os.path.join(cfg, "location.json"), encoding="utf-8") as f:
            goal = json.load(f)[0]["pos"]
        final = true_distance(loc[-1], goal)
        ok += info["success"]
        print(f"[demo] episode {os.path.basename(ep)}: images={n_img} start=({loc[0][0]:.2f}, {loc[0][1]:.2f}) "
              f"path={path_len:.2f} m final_dist_to_goal={final:.2f} m success={info['success']} "
              f"collision_steps={info['collision']} too_long={info['Too_long']}")
    print(f"[demo] collected {len(eps)} episodes, {ok} reached the goal")
    print(f"[demo] RESULT: {'PASS' if eps and ok > 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
