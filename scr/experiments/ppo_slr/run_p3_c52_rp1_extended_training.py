"""P3-C52-RP1 genuine extension of the C48-RP1 training record.

This script deliberately leaves the original C48-RP1 entry point and its
50-update checkpoint untouched.  It reuses the same proposal records,
feature order, parent-family split, optimizer and PPO loss, while exposing
the requested 200 supervised epochs and 1000 PPO updates for three seeds.
"""
from __future__ import annotations
import hashlib, json, random, sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'scr/experiments/ppo_slr'
sys.path[:0] = [str(ROOT/'scr'), str(HERE)]
import run_p3_c48_rp1_leak_free_masked_ppo as base

OUT_ROOT = ROOT / 'results/p3_c52_rp1_extended_training'
SEEDS = (48481, 48482, 48483)
SUP_EPOCHS = 200
PPO_UPDATES = 1000
PPO_EPOCHS = 4
VAL_INTERVAL = 50
EPS = 1e-9


def _split(rows):
    # Identical deterministic family split to C48-RP1; no development/test
    # data enters either side.
    fams = sorted({r['family_id'] for r in rows})
    val_fams = set(fams[::5])
    train = [r for r in rows if r['family_id'] not in val_fams]
    val = [r for r in rows if r['family_id'] in val_fams]
    return train, val, sorted(val_fams)


def _validation_summary(val_rows):
    js = []
    gains = []
    for r in val_rows:
        a = r.get('actual_execution') or {}
        if a.get('explicit_valid') and a.get('feasible') and a.get('J') is not None:
            js.append(float(a['J']))
            gains.append(float(r.get('actual_gain', 0.0)))
    return {
        'count': len(js),
        'mean_J': sum(js)/len(js) if js else None,
        'mean_gain_vs_IG': sum(gains)/len(gains) if gains else None,
        'feasible_count': len(js),
    }


def train_one(rows, seed):
    random.seed(seed); torch.manual_seed(seed)
    train, val, val_fams = _split(rows)
    out = OUT_ROOT / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    model = base.MaskedPlanPolicy()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    X = torch.tensor([base.vector(r['observation']) for r in train], dtype=torch.float32)
    y = torch.tensor([r['label'] for r in train], dtype=torch.float32)
    mask = torch.tensor([r['observation']['plan_mask'] for r in train], dtype=torch.float32)
    logs = []
    # Save the actual untrained state so the extension has a reproducible
    # initialization checkpoint separate from C48-RP1.
    torch.save({'state_dict': model.state_dict(), 'seed': seed,
                'features': base.FEATURES, 'updates': 0}, out/'checkpoint_update_0000.pt')
    for epoch in range(1, SUP_EPOCHS + 1):
        logits = model.logits(X)
        per = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
        loss = torch.where(mask > 0, per, torch.zeros_like(per)).sum()/mask.sum().clamp_min(1.0)
        opt.zero_grad(); loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)); opt.step()
        with torch.no_grad():
            pred = (torch.sigmoid(model.logits(X)) >= .5).float()
            train_acc = float((pred == y).float()[mask > 0].mean()) if bool(mask.sum()) else None
            vx = torch.tensor([base.vector(r['observation']) for r in val], dtype=torch.float32)
            vy = torch.tensor([r['label'] for r in val], dtype=torch.float32)
            vm = torch.tensor([r['observation']['plan_mask'] for r in val], dtype=torch.float32)
            vloss = nn.functional.binary_cross_entropy_with_logits(model.logits(vx), vy, reduction='none')
            vloss = torch.where(vm > 0, vloss, torch.zeros_like(vloss)).sum()/vm.sum().clamp_min(1.0)
            vp = (torch.sigmoid(model.logits(vx)) >= .5).float()
            val_acc = float((vp == vy).float()[vm > 0].mean()) if bool(vm.sum()) else None
        logs.append({'stage':'supervised', 'epoch':epoch, 'loss':float(loss.detach()),
                     'val_loss':float(vloss.detach()), 'grad_norm':grad_norm,
                     'train_acc':train_acc, 'val_acc':val_acc})
    torch.save({'state_dict': model.state_dict(), 'seed': seed,
                'features': base.FEATURES, 'updates': 0,
                'supervised_epochs': SUP_EPOCHS}, out/'checkpoint_after_supervised.pt')

    for update in range(1, PPO_UPDATES + 1):
        with torch.no_grad():
            old_logit = model.logits(X); old_p = torch.sigmoid(old_logit)
            dist = torch.distributions.Bernoulli(probs=old_p.clamp(1e-5, 1-1e-5))
            act = dist.sample(); old_lp = dist.log_prob(act)
            rewards = torch.tensor([float(r.get('actual_gain', 0.0)) for r in train], dtype=torch.float32) * act
        adv = (rewards - rewards.mean())/(rewards.std(unbiased=False) + 1e-8)
        valid = mask.bool(); epoch_rows = []
        for ep in range(PPO_EPOCHS):
            p = torch.sigmoid(model.logits(X)).clamp(1e-5, 1-1e-5)
            lp = torch.distributions.Bernoulli(probs=p).log_prob(act)
            ratio = torch.exp(lp - old_lp); clipped = torch.clamp(ratio, .8, 1.2)
            surr = torch.minimum(ratio*adv, clipped*adv)
            loss = -(surr*valid.float()).sum()/valid.float().sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)); opt.step()
            with torch.no_grad():
                kl = float((old_lp[valid] - lp[valid]).mean()) if bool(valid.sum()) else 0.0
                clip_frac = float(((ratio != clipped)[valid]).float().mean()) if bool(valid.sum()) else 0.0
                entropy = float(torch.distributions.Bernoulli(probs=p).entropy()[valid].mean()) if bool(valid.sum()) else 0.0
            epoch_rows.append({'epoch':ep+1, 'loss':float(loss.detach()), 'grad_norm':grad_norm,
                               'ratio_mean':float(ratio[valid].mean()) if bool(valid.sum()) else 1.0,
                               'clip_fraction':clip_frac, 'approx_kl':kl, 'entropy':entropy})
        rec = {'stage':'ppo', 'update':update,
               'old_logprob_mean':float(old_lp[valid].mean()) if bool(valid.sum()) else 0.0,
               'adv_mean':float(adv[valid].mean()) if bool(valid.sum()) else 0.0,
               'reward_mean':float(rewards[valid].mean()) if bool(valid.sum()) else 0.0,
               'reward_std':float(rewards[valid].std(unbiased=False)) if bool(valid.sum()) else 0.0,
               'epochs':epoch_rows}
        if update % VAL_INTERVAL == 0 or update == 1:
            rec['heldout_validation'] = _validation_summary(val)
        logs.append(rec)
        if update in (200, 500, 1000):
            torch.save({'state_dict': model.state_dict(), 'seed':seed,
                        'features':base.FEATURES, 'updates':update,
                        'supervised_epochs':SUP_EPOCHS, 'ppo_epochs':PPO_EPOCHS,
                        'train_families':sorted({r['family_id'] for r in train}),
                        'validation_families':val_fams}, out/f'checkpoint_update_{update:04d}.pt')
    final = out/'checkpoint_final.pt'
    torch.save({'state_dict':model.state_dict(), 'seed':seed, 'features':base.FEATURES,
                'updates':PPO_UPDATES, 'supervised_epochs':SUP_EPOCHS,
                'ppo_epochs':PPO_EPOCHS, 'train_families':sorted({r['family_id'] for r in train}),
                'validation_families':val_fams}, final)
    sha = hashlib.sha256(final.read_bytes()).hexdigest()
    (out/'training_log.json').write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding='utf8')
    manifest = {'seed':seed, 'checkpoint':str(final), 'sha256':sha,
                'source_entrypoint':'run_p3_c48_rp1_leak_free_masked_ppo.py',
                'supervised_epochs':SUP_EPOCHS, 'ppo_updates':PPO_UPDATES,
                'ppo_epochs_per_update':PPO_EPOCHS, 'features':base.FEATURES,
                'train_rows':len(train), 'validation_rows':len(val),
                'validation_family_count':len(val_fams), 'validation_families':val_fams,
                'validation_protocol':'frozen held-out real proposal episodes; no MK07-MK10 access'}
    (out/'checkpoint_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    return manifest


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, choices=SEEDS)
    args = ap.parse_args()
    rows_path = base.OUT/'training_proposals.jsonl'
    if not rows_path.exists():
        rows = base.collect()
    else:
        rows = base.load_rows()
    seeds = [args.seed] if args.seed else list(SEEDS)
    result = [train_one(rows, seed) for seed in seeds]
    (OUT_ROOT/'run_manifest.json').write_text(json.dumps({'seeds':result,
        'source_rows':str(rows_path), 'formal_test_accessed':False}, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

