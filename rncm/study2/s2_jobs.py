"""Study 2 job list for s2_sched.py, in launch-priority order (prereg/S2.md section 2; COMPUTE.md section 7).
Each job: name, kind (gpu / cpu), args (script relative to rncm/ + arguments), done (file that marks completion),
deps (files that must exist), wall_h (limit; training scripts get --max_wall_h too), mem_gb (per-process cap)."""
import os

RNCM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(RNCM, "runs", "s2")
RES2 = os.path.join(RNCM, "results", "s2")
f = os.path.join
TOK_WALL = dict(B_flat=4.0, A_att=4.0, A_T=4.0, A_ovr=4.0, B_res=4.5)
S1GEN = dict(A=f(RNCM, "runs", "s1", "gen_A", "gen.pt"), B=f(RNCM, "runs", "s1", "gen_B", "gen.pt"))


def tok_done(arm):
    return f(RNCM, "runs", "s1", f"tok_{arm}", "tok.pt") if arm in ("A", "B") else f(R2, f"tok_{arm}", "tok.pt")


# 240k generators: name -> (tokenizer arm, extra args)
GENS = dict(B_ref240=("B", []), A_ref240=("A", []), B_fine=("B", ["--fine_only"]), B_flat=("B_flat", []),
            A_att=("A_att", []), A_T=("A_T", []), A_ovr=("A_ovr", []), B_res=("B_res", []),
            B_ctxA=("B", ["--ctx_arm", "A"]), B_ref240_s41=("B", ["--seed", "41"]))


def gen_job(name):
    arm, extra = GENS[name]
    return dict(name=f"gen_{name}", kind="gpu", args=["study2/train_gen2.py", "--arm", arm, "--name", name, "--max_wall_h", "2.3"] + extra,
                done=f(R2, f"gen_{name}", "gen.pt"), deps=[tok_done(arm)] + ([tok_done("A")] if "--ctx_arm" in extra else []),
                wall_h=2.5, mem_gb=7.2)


def tok_job(arm):
    return dict(name=f"tok_{arm}", kind="gpu", args=["study2/train_tok2.py", "--arm", arm, "--max_wall_h", str(TOK_WALL[arm] - 0.2)],
                done=tok_done(arm), deps=[], wall_h=TOK_WALL[arm], mem_gb=7.2)


def eval_jobs(name):
    """fwd-core evaluation (+ D1-core) of a 240k generator, then CPU scoring."""
    arm, extra = GENS[name]
    g = f(R2, f"gen_{name}", "gen.pt")
    ev = f(R2, "eval", name)
    out = [dict(name=f"eval_{name}", kind="gpu", args=["study2/eval2.py", "gen", "--name", name, "--tok_arm", arm, "--gen", g]
                + (["--fine_only"] if "--fine_only" in extra else []) + (["--ctx_arm", "A"] if "--ctx_arm" in extra else []),
                done=f(ev, "DONE_gen"), deps=[g], wall_h=1.5, mem_gb=8.4),
           dict(name=f"score_{name}", kind="cpu", args=["study2/eval2.py", "score", "--name", name], done=f(ev, "DONE_score"),
                deps=[f(ev, "DONE_gen")], wall_h=3.0, restarts=2000)]
    if "--fine_only" not in extra:   # D1-core is undefined for a generator without coarse levels
        out += [dict(name=f"d1core_{name}", kind="gpu", args=["study2/d1_coarse.py", "gen", "--name", name, "--tok_arm", arm, "--gen", g, "--core"]
                     + (["--ctx_arm", "A"] if "--ctx_arm" in extra else []),
                     done=f(R2, "d1", name, "DONE_gen"), deps=[g], wall_h=1.5, mem_gb=8.4),
                dict(name=f"d1score_{name}", kind="cpu", args=["study2/d1_coarse.py", "score", "--name", name],
                     done=f(R2, "d1", name, "DONE_score"), deps=[f(R2, "d1", name, "DONE_gen")], wall_h=3.0, restarts=2000)]
    return out


def d1_full(arm):
    return [dict(name=f"d1_{arm}", kind="gpu", args=["study2/d1_coarse.py", "gen", "--name", arm, "--tok_arm", arm, "--gen", S1GEN[arm]],
                 done=f(R2, "d1", arm, "DONE_gen"), deps=[], wall_h=1.5, mem_gb=8.4),
            dict(name=f"d1score_{arm}", kind="cpu", args=["study2/d1_coarse.py", "score", "--name", arm],
                 done=f(R2, "d1", arm, "DONE_score"), deps=[f(R2, "d1", arm, "DONE_gen")], wall_h=6.0, restarts=2000)]


def jobs():
    J = []
    J += d1_full("B")[:1] + [tok_job("B_flat"), tok_job("A_att")]
    # smoke tests of eval2 (hierarchical and fine-only paths) on Study 1's B generator, 256 contexts, before real evaluations
    J += [dict(name="smoke_eval2", kind="gpu", args=["study2/eval2.py", "gen", "--name", "S1B", "--tok_arm", "B", "--gen", S1GEN["B"],
               "--limit", "256"], done=f(R2, "eval", "S1B_smoke", "DONE_gen"), deps=[], wall_h=0.5, mem_gb=8.4),
          dict(name="smoke_eval2_fine", kind="gpu", args=["study2/eval2.py", "gen", "--name", "S1B_fine", "--tok_arm", "B", "--gen",
               S1GEN["B"], "--limit", "256", "--fine_only"], done=f(R2, "eval", "S1B_fine_smoke", "DONE_gen"), deps=[], wall_h=0.5, mem_gb=8.4),
          dict(name="smoke_score2", kind="cpu", args=["study2/eval2.py", "score", "--name", "S1B", "--limit", "256"],
               done=f(R2, "eval", "S1B_smoke", "DONE_score"), deps=[f(R2, "eval", "S1B_smoke", "DONE_gen")], wall_h=1.0, restarts=2000)]
    J += [dict(name="smoke_h9", kind="gpu", args=["study2/h9_ci.py", "gen", "--arm", "B", "--limit", "64"],
               done=f(R2, "h9", "B_smoke", "DONE_gen"), deps=[], wall_h=0.5, mem_gb=8.4),
          dict(name="smoke_h9score", kind="cpu", args=["study2/h9_ci.py", "score", "--arm", "B", "--limit", "64"],
               done=f(R2, "h9", "B_smoke", "DONE_score"), deps=[f(R2, "h9", "B_smoke", "DONE_gen")], wall_h=1.0, restarts=2000)]
    J += d1_full("A")[:1]
    J += [dict(name="h0_metrics", kind="cpu", args=["study2/h0_metrics.py"], done=f(RES2, "h0_metrics.json"), deps=[], wall_h=4.0, restarts=2000)]
    J += d1_full("B")[1:] + d1_full("A")[1:]
    J += [gen_job("B_ref240"), gen_job("A_ref240"), tok_job("A_T"), tok_job("B_res"), tok_job("A_ovr")]
    for name in ("B_ref240", "A_ref240"):
        J += eval_jobs(name)
    # launch order only (amendment 19:27): the two longest tokenizers (B_res about 3.3 h packed, A_ovr about 2.8 h)
    # go before the short generator / evaluation jobs, so the critical path starts early and the GPU stays packed.
    # Every item still runs; budget priority (prereg section 2) governs only deferral if the cap binds.
    for name in ("B_fine", "B_flat"):
        J += [gen_job(name)] + eval_jobs(name)
    J += [gen_job(n) for n in ("A_att", "A_T", "A_ovr", "B_res")]     # launch order only: generators before evaluations
    for name in ("A_att", "A_T", "A_ovr", "B_res"):
        J += eval_jobs(name)
    J += [dict(name=f"h6_S1{arm}", kind="gpu", args=["study2/eval2.py", "gen", "--name", f"S1{arm}", "--tok_arm", arm, "--gen", S1GEN[arm],
               "--natural_only"], done=f(R2, "eval", f"S1{arm}", "DONE_gen"), deps=[], wall_h=0.5, mem_gb=8.4) for arm in "BA"]
    J += [dict(name=f"h9_{arm}", kind="gpu", args=["study2/h9_ci.py", "gen", "--arm", arm], done=f(R2, "h9", arm, "DONE_gen"),
               deps=[], wall_h=1.5, mem_gb=8.4) for arm in "BA"]
    J += [dict(name=f"h9score_{arm}", kind="cpu", args=["study2/h9_ci.py", "score", "--arm", arm], done=f(R2, "h9", arm, "DONE_score"),
               deps=[f(R2, "h9", arm, "DONE_gen")], wall_h=4.0, restarts=2000) for arm in "BA"]
    for name in ("B_ctxA", "B_ref240_s41"):
        J += [gen_job(name)] + eval_jobs(name)
    # priority guard (00:15): the memory check let lower-priority generators (7.2 GB) start ahead of the 8.4 GB H9 / H6 /
    # evaluation jobs. Seed 41 (prereg section 1.1, last in the priority list) now waits until H9, H6 and every arm's
    # evaluation have been generated, so it cannot take budget from a higher-priority item.
    hi = [f(R2, "h9", a, "DONE_gen") for a in "BA"] + [f(R2, "eval", f"S1{a}", "DONE_gen") for a in "BA"] + \
         [f(R2, "eval", n, "DONE_gen") for n in ("A_att", "A_T", "A_ovr", "B_res")]
    for j in J:
        if j["name"] == "gen_B_ref240_s41":
            j["deps"] = j["deps"] + hi + [f(R2, "allow_s41")]   # budget gate (00:40): see PROGRESS_S2.md
    return J
