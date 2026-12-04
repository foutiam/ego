"""02 object_contact_s4_track, whole-segment stage: GTSAM factor graph (runtime/envs/gtsam, conda-forge gtsam 4.3).

Variables: one Pose3 per exposure (cup centre + axis = body z; rotation about z is unobservable and gets a
huge sigma), one grip Pose3 per hold phase (cup in the 01 wrist frame).
Factors (robust Huber kernels on measurements):
  * pose measurement: FoundationPose per-exposure pose that passed the both-eye checks; sigma from its
    image quality (positionQuality / orientationQuality);
  * motion smoothness: Between(identity) on consecutive exposures, sigma grows with dt (free motion);
  * rest: tight Between(identity) between consecutive exposures outside holds where the cup does not move
    (static at rest);
  * hold (wrist-rigid with slip allowance): O_i = W_i * G_h for exposures with a 01 wrist pose inside a
    hold phase; slip sigma per frame;
Marginal covariances give per-exposure position / orientation uncertainty (axial rotation excluded).

  python s4_graph.py --input graph-input.npz --output graph-output.npz
"""
import argparse
import json

import numpy as np

CONFIG = dict(meas_pos_m=.004, meas_rot_rad=.06, meas_huber=3.0, free_pos_m_per_s=.6, free_rot_rad_per_s=3.,
              rest_pos_m=.0015, rest_rot_rad=.01, slip_pos_m=.015, slip_rot_rad=.2, axial_sigma_rad=10.,
              grip_prior_pos_m=.5, grip_prior_rot_rad=3., regrasp_pos_m=.03, regrasp_rot_rad=.15, onset_pos_m=.006, onset_rot_rad=.04, tilt_keep_rad=.03, grip_ref_rot_rad=.15,
              hidden_grip_rot_rad=.6, support_height_m=.004, upright_sigma=.03)


def frame_from_axis(axis):
    z = np.asarray(axis, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 1., 0], z) if abs(z[1]) < .9 else np.cross([1., 0, 0], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    import gtsam
    from gtsam.symbol_shorthand import G, X
    z = np.load(a.input, allow_pickle=False)
    t = z['times']
    n = len(t)
    meas_ok, C, A, qp, qo = z['meas_valid'], z['centers'], z['axes'], z['pos_quality'], z['ori_quality']
    wrist_ok, WR, Wt, hold_id, rest = z['wrist_valid'], z['wrist_R'], z['wrist_t'], z['hold_id'], z['rest']
    slip_scale = z['slip_scale'] if 'slip_scale' in z.files else np.ones(len(z['times']))
    get = lambda k, d: z[k] if k in z.files else d
    onset = get('onset_tight', np.zeros(len(z['times']), bool))
    upright = get('upright', np.zeros(len(z['times']), bool))
    plane = get('support_plane', np.zeros(4))
    tilt = get('tilt_keep', np.zeros(len(z['times']), bool))
    ori_scale = get('ori_sigma_scale', np.ones(len(z['times'])))     # optional per-measurement tilt sigma factor (>= 1)
    cfg = dict(CONFIG, **json.loads(str(z['config'])) if 'config' in z.files else {})
    # Body frame: z = the 07 symmetry axis for a symmetric object (rotation about it unobservable, huge sigma);
    # a non-symmetric object uses its measured full rotation and a normal sigma about every axis.
    symmetric = bool(z['symmetric']) if 'symmetric' in z.files else True
    RM = z['rots'] if 'rots' in z.files else np.stack([frame_from_axis(a) for a in A])
    if not symmetric:
        cfg['axial_sigma_rad'] = cfg['meas_rot_rad']
    graph = gtsam.NonlinearFactorGraph()
    init = gtsam.Values()
    # Initial values: measurements, interpolated in between (nearest measured axis).
    idx = np.flatnonzero(meas_ok)
    if len(idx) == 0:
        raise SystemExit('no measurements')
    for i in range(n):
        j = idx[np.argmin(np.abs(idx - i))]
        if meas_ok[i]:
            c = C[i]
        else:
            k0 = idx[idx < i]
            k1 = idx[idx > i]
            if len(k0) and len(k1):
                u = (t[i] - t[k0[-1]]) / (t[k1[0]] - t[k0[-1]])
                c = (1 - u) * C[k0[-1]] + u * C[k1[0]]
            else:
                c = C[j]
        init.insert(X(i), gtsam.Pose3(gtsam.Rot3(RM[j]), gtsam.Point3(*c)))

    def diag(rot, pos):
        return gtsam.noiseModel.Diagonal.Sigmas(np.r_[rot, pos])

    huber = gtsam.noiseModel.mEstimator.Huber.Create(cfg['meas_huber'])
    for i in idx:
        s_pos = cfg['meas_pos_m'] / max(float(qp[i]), .2)
        s_rot = cfg['meas_rot_rad'] / max(float(qo[i]), .2) * max(1., float(ori_scale[i]))
        noise = gtsam.noiseModel.Robust.Create(huber, diag([s_rot, s_rot, cfg['axial_sigma_rad']], [s_pos] * 3))
        graph.add(gtsam.PriorFactorPose3(X(i), gtsam.Pose3(gtsam.Rot3(RM[i]), gtsam.Point3(*C[i])), noise))
    for i in range(n - 1):
        dt = max(t[i + 1] - t[i], 1e-3)
        if rest[i] and rest[i + 1]:
            noise = diag([cfg['rest_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['rest_pos_m']] * 3)
        elif onset[i] and onset[i + 1]:
            noise = diag([cfg['onset_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['onset_pos_m']] * 3)
        elif tilt[i] and tilt[i + 1]:
            # hidden in the hand: tilt kept in the world, position free (the hold factor moves it with the wrist)
            noise = diag([cfg['tilt_keep_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['free_pos_m_per_s'] * dt] * 3)
        else:
            noise = diag([cfg['free_rot_rad_per_s'] * dt] * 2 + [cfg['axial_sigma_rad']], [cfg['free_pos_m_per_s'] * dt] * 3)
        graph.add(gtsam.BetweenFactorPose3(X(i), X(i + 1), gtsam.Pose3(), noise))
    # Hold: O_i = W_i * G_h  <=>  Between(G_h, O_i) measured by W_i in a custom factor.
    holds = sorted({int(h) for h in hold_id if h >= 0})
    slip = diag([cfg['slip_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['slip_pos_m']] * 3)

    def hold_error(W):
        def err(this, values, jacobians):
            g = values.atPose3(this.keys()[0])
            o = values.atPose3(this.keys()[1])
            pred = W.compose(g)
            Hp = np.zeros((6, 6), order='F')
            Ho = np.zeros((6, 6), order='F')
            e = pred.localCoordinates(o)
            if jacobians is not None:
                # Numerical Jacobians (small graph; clarity over speed).
                eps = 1e-6
                for k in range(6):
                    d = np.zeros(6); d[k] = eps
                    Hp[:, k] = (W.compose(g.retract(d)).localCoordinates(o) - e) / eps
                    Ho[:, k] = (pred.localCoordinates(o.retract(d)) - e) / eps
                jacobians[0] = Hp
                jacobians[1] = Ho
            return e
        return err

    grip_init = {}
    for h in holds:
        members = [i for i in range(n) if hold_id[i] == h and wrist_ok[i]]
        if not members:
            continue
        W0 = gtsam.Pose3(gtsam.Rot3(WR[members[0]]), gtsam.Point3(*Wt[members[0]]))
        meas = [i for i in members if meas_ok[i]] or members
        o0 = init.atPose3(X(meas[0]))
        Wm = gtsam.Pose3(gtsam.Rot3(WR[meas[0]]), gtsam.Point3(*Wt[meas[0]]))
        grip_init[h] = Wm.between(o0)
        ref = [i for i in members if get('grip_ref', np.zeros(n, bool))[i]]
        if ref:   # grip rotation predicted from the rest pose (picking up does not turn the object in the hand)
            g_R = gtsam.Rot3(z['grip_ref_R'][ref[0]])
            grip_init[h] = gtsam.Pose3(g_R, grip_init[h].translation())
            graph.add(gtsam.PriorFactorPose3(G(h), grip_init[h], diag([cfg['grip_ref_rot_rad']] * 2 + [cfg['axial_sigma_rad']],
                                                                      [cfg['grip_prior_pos_m']] * 3)))
        init.insert(G(h), grip_init[h])
        graph.add(gtsam.PriorFactorPose3(G(h), grip_init[h], diag([cfg['grip_prior_rot_rad']] * 3, [cfg['grip_prior_pos_m']] * 3)))
        for i in members:
            W = gtsam.Pose3(gtsam.Rot3(WR[i]), gtsam.Point3(*Wt[i]))
            sc = float(slip_scale[i])
            rot = cfg['slip_rot_rad'] * sc if not tilt[i] else cfg['hidden_grip_rot_rad']
            noise = slip if (sc == 1. and not tilt[i]) else diag([rot] * 2 + [cfg['axial_sigma_rad']], [cfg['slip_pos_m'] * sc] * 3)
            graph.add(gtsam.CustomFactor(noise, [G(h), X(i)], hold_error(W)))
    # Item 2: a resting cup stands on the support plane (base height 0) and is upright (|axis . n| = 1).
    plane = np.atleast_2d(plane)
    if plane.shape[0] == 1:
        plane = np.repeat(plane, len(z['times']), 0)
    hull = z['hull_body'] if 'hull_body' in z.files else np.zeros((0, 3))
    stable_n = z['stable_normals_body'] if 'stable_normals_body' in z.files else np.zeros((0, 3))
    sup_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([cfg['support_height_m'], cfg['upright_sigma']]))

    def make_support(nrm, off):
        def on_support(this, values, jacobians):
            def res(pose):
                c, R = np.asarray(pose.translation()), pose.rotation().matrix()
                low = float(np.min((hull @ R.T + c) @ nrm) + off)            # lowest mesh point on the plane
                face = float(np.min(1. + (stable_n @ R.T) @ nrm)) if len(stable_n) else 0.   # resting on a stable face
                return np.array([low, face])
            pose = values.atPose3(this.keys()[0])
            e = res(pose)
            if jacobians is not None:
                J = np.zeros((2, 6), order='F')
                for k in range(6):
                    d = np.zeros(6); d[k] = 1e-6
                    J[:, k] = (res(pose.retract(d)) - e) / 1e-6
                jacobians[0] = J
            return e
        return on_support
    for i in np.flatnonzero(upright):
        if np.linalg.norm(plane[i, :3]) > 0 and len(hull):
            graph.add(gtsam.CustomFactor(sup_noise, [X(int(i))], make_support(plane[i, :3], float(plane[i, 3]))))
    # Regrasp (contact-set change between adjacent hold segments): the grip may shift, but the cup does not
    # turn far in the hand at that instant -- link consecutive grips (translation loose, tilt tight-ish).
    ends = {h: max(i for i in range(n) if hold_id[i] == h) for h in grip_init}
    starts = {h: min(i for i in range(n) if hold_id[i] == h) for h in grip_init}
    for h in grip_init:
        nxt = [q for q in grip_init if starts[q] == ends[h] + 1]
        for q in nxt:
            graph.add(gtsam.BetweenFactorPose3(G(h), G(q), gtsam.Pose3(),
                      diag([cfg['regrasp_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['regrasp_pos_m']] * 3)))
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(100)
    result = gtsam.LevenbergMarquardtOptimizer(graph, init, params).optimize()
    marg = gtsam.Marginals(graph, result)
    Cs, As, sp, so = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    cov6 = np.zeros((n, 6, 6))           # marginal covariance in the body tangent space: (rot rad x3, trans m x3)
    for i in range(n):
        p = result.atPose3(X(i))
        Cs[i] = p.translation()
        As[i] = p.rotation().matrix()[:, 2]
        cov = marg.marginalCovariance(X(i))
        cov6[i] = cov
        R = p.rotation().matrix()
        Pt = R @ cov[3:, 3:] @ R.T        # tangent translation is in the body frame
        sp[i] = float(np.sqrt(np.trace(Pt)))
        so[i] = float(np.degrees(np.sqrt(cov[0, 0] + cov[1, 1])))
    grips = {str(h): dict(R=result.atPose3(G(h)).rotation().matrix().tolist(), t=list(result.atPose3(G(h)).translation()))
             for h in grip_init}
    Rs = np.stack([result.atPose3(X(i)).rotation().matrix() for i in range(n)])
    np.savez(a.output, centers=Cs, axes=As, rots=Rs, pos_sigma_m=sp, ori_sigma_deg=so,
             error_before=graph.error(init), error_after=graph.error(result), grips=json.dumps(grips), cov6=cov6,
             factors=graph.size())
    print(json.dumps(dict(n=n, measurements=int(meas_ok.sum()), holds=len(grip_init), factors=int(graph.size()),
                          error_before=float(graph.error(init)), error_after=float(graph.error(result)))))


if __name__ == '__main__':
    main()
