"""02 S4 + touch v3 whole-segment stage (testing): the v2 GTSAM graph (s4_graph.py, copied, unchanged factors)
plus v3 additions, all optional inputs of graph-input.npz:
  * hold_mode per exposure (0 none, 1 rest, 2 rigid, 3 pinch, 4 slip, 5 free; s4v3_modes.py): rigid keeps the v2
    stable slip, pinch frees the tilt in the grip, slip widens the grip, rest / free drop the wrist factor;
  * grip_init (pickup binding): initial grip of a hold from the last rest pose before contact and the wrist there;
  * contact factors (hand surface from 03, object SDF from the 07 mesh in the body frame): hand-surface points must
    not enter the object material (one-sided), anchors of touch sites in contact lie on the object surface (Huber).

Below: the v2 description.
02 object_contact_s4_track, whole-segment stage: GTSAM factor graph (runtime/envs/gtsam, conda-forge gtsam 4.3).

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
              rest_pos_m=.0015, rest_rot_rad=.01, slip_pos_m=.015, slip_rot_rad=.08, axial_sigma_rad=10.,
              grip_prior_pos_m=.5, grip_prior_rot_rad=3., regrasp_pos_m=.03, regrasp_rot_rad=.15, onset_pos_m=.006, onset_rot_rad=.04, tilt_keep_rad=.03,
              hidden_grip_rot_rad=.6, support_height_m=.004, upright_sigma=.03,
              pinch_rot_rad=.6, slip_mode_scale=3., pen_sigma_m=.003, contact_sigma_m=.008, contact_huber=1.5,
              max_pen_points=16, pen_select_m=.02, grip_bind_pos_m=.02, grip_bind_rot_rad=.15,
              in_wrist_pos_m=.003, in_wrist_rot_rad=.01)


class SDF:
    """Body-frame signed distance from the grid written by s4v3_contact.ObjectSDF (axisymmetric: (r, z) grid)."""

    def __init__(self, z):
        from scipy.interpolate import RegularGridInterpolator
        self.axi = bool(z['sdf_axisymmetric'])
        self.lo, self.hi = z['sdf_lo'], z['sdf_hi']
        g = z['sdf_grid']
        axes = [np.linspace(self.lo[k], self.hi[k], g.shape[k]) for k in range(g.ndim)]
        self.f = RegularGridInterpolator(axes, g, bounds_error=False, fill_value=None)

    def __call__(self, P):
        P = np.asarray(P, float)
        if self.axi:
            P = np.c_[np.linalg.norm(P[:, :2], axis=1), P[:, 2]]
        q = np.clip(P, self.lo, self.hi)
        return self.f(q) + np.linalg.norm(P - q, axis=-1)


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
    anchor = get('meas_anchor', np.zeros(n, bool))
    drop = get('meas_drop', np.zeros(n, bool))
    no_rot = get('meas_orientation_unusable', np.zeros(n, bool))
    for i in idx:
        if drop[i]:
            continue      # v3 fusion: the grip prediction explains this exposure's masks at least as well
        s_pos = cfg['meas_pos_m'] / max(float(qp[i]), .2)
        s_rot = cfg['meas_rot_rad'] / max(float(qo[i]), .2)
        if no_rot[i]:
            # 02 measurement without a usable orientation (single eye): position only, its tilt carries no weight
            s_rot = cfg['axial_sigma_rad']
        base = diag([s_rot, s_rot, cfg['axial_sigma_rad']], [s_pos] * 3)
        # v3 fusion: a measurement the masks confirm against the grip prediction is not down-weighted as an outlier
        noise = base if anchor[i] else gtsam.noiseModel.Robust.Create(huber, base)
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

    mode = get('hold_mode', np.zeros(n, int))
    gi_ok = get('grip_init_valid', np.zeros(0, bool))
    gi_R, gi_t = get('grip_init_R', np.zeros((0, 3, 3))), get('grip_init_t', np.zeros((0, 3)))
    grip_init = {}
    grip_source = {}
    for h in holds:
        # v3: rest / free exposures inside a hold run are not tied to the wrist
        members = [i for i in range(n) if hold_id[i] == h and wrist_ok[i] and mode[i] not in (1, 5)]
        if not members:
            continue
        meas = [i for i in members if meas_ok[i]] or members
        o0 = init.atPose3(X(meas[0]))
        Wm = gtsam.Pose3(gtsam.Rot3(WR[meas[0]]), gtsam.Point3(*Wt[meas[0]]))
        grip_init[h] = Wm.between(o0)
        grip_source[h] = 'first_measurement'
        if h < len(gi_ok) and gi_ok[h]:
            # pickup binding (V7): the grip the object had when the hand closed on it at rest
            grip_init[h] = gtsam.Pose3(gtsam.Rot3(gi_R[h]), gtsam.Point3(*gi_t[h]))
            grip_source[h] = 'pickup_binding'
            for i in members:
                if not meas_ok[i]:
                    W = gtsam.Pose3(gtsam.Rot3(WR[i]), gtsam.Point3(*Wt[i]))
                    init.update(X(i), W.compose(grip_init[h]))
        init.insert(G(h), grip_init[h])
        bs = get('grip_bind_sigma', np.zeros((0, 2)))
        if grip_source[h] == 'pickup_binding' and h < len(bs) and bs[h][0] > 0:
            gb = get('grip_bracketed', None)
            # pre-rest -> wrist -> post-rest verified grip, else the rigid-rule grip (same prior, honest label)
            grip_source[h] = 'bracketed_grasp' if (gb is None or (h < len(gb) and gb[h])) else 'rigid_hold'
            prior = diag([float(bs[h][1])] * 2 + [cfg['axial_sigma_rad']], [float(bs[h][0])] * 3)
        elif grip_source[h] == 'pickup_binding':
            prior = diag([cfg['grip_bind_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['grip_bind_pos_m']] * 3)
        else:
            prior = diag([cfg['grip_prior_rot_rad']] * 3, [cfg['grip_prior_pos_m']] * 3)
        graph.add(gtsam.PriorFactorPose3(G(h), grip_init[h], prior))
        for i in members:
            W = gtsam.Pose3(gtsam.Rot3(WR[i]), gtsam.Point3(*Wt[i]))
            sc = float(slip_scale[i])
            if mode[i] == 4:
                sc = max(sc, cfg['slip_mode_scale'])
            rot = cfg['slip_rot_rad'] * sc if not tilt[i] else cfg['hidden_grip_rot_rad']
            if mode[i] == 3:
                rot = max(rot, cfg['pinch_rot_rad'])
            noise = slip if (sc == 1. and not tilt[i] and mode[i] not in (3, 4)) else diag([rot] * 2 + [cfg['axial_sigma_rad']], [cfg['slip_pos_m'] * sc] * 3)
            graph.add(gtsam.CustomFactor(noise, [G(h), X(i)], hold_error(W)))
    # v3: verified rest stretches next to a bracketed grasp keep the object at its rest pose (position and tilt)
    if 'rest_prior_valid' in z.files:
        sig = np.asarray(z['rest_prior_sigma'], float)
        for i in np.flatnonzero(z['rest_prior_valid']):
            sp_, sr_ = (float(x) for x in (sig[i] if sig.ndim == 2 else sig))     # per exposure or one pair
            rp_noise = diag([sr_] * 2 + [cfg['axial_sigma_rad']], [sp_] * 3)
            graph.add(gtsam.PriorFactorPose3(X(int(i)), gtsam.Pose3(gtsam.Rot3(z['rest_prior_R'][i]),
                                                                    gtsam.Point3(*z['rest_prior_t'][i])), rp_noise))
    # v3: inside a hold the object moves smoothly IN THE WRIST FRAME (a correction from a measurement spreads over
    # its neighbours instead of a jump between measured and unmeasured exposures)
    def rel_error(W0, W1):
        def err(this, values, jacobians):
            def res(o0, o1):
                return W0.between(o0).localCoordinates(W1.between(o1))
            o0, o1 = values.atPose3(this.keys()[0]), values.atPose3(this.keys()[1])
            e = res(o0, o1)
            if jacobians is not None:
                J0, J1 = np.zeros((6, 6), order='F'), np.zeros((6, 6), order='F')
                for k in range(6):
                    d = np.zeros(6); d[k] = 1e-6
                    J0[:, k] = (res(o0.retract(d), o1) - e) / 1e-6
                    J1[:, k] = (res(o0, o1.retract(d)) - e) / 1e-6
                jacobians[0], jacobians[1] = J0, J1
            return e
        return err
    in_wrist = diag([cfg['in_wrist_rot_rad']] * 2 + [cfg['axial_sigma_rad']], [cfg['in_wrist_pos_m']] * 3)
    for i in range(n - 1):
        if (mode[i] in (2, 3, 4) and mode[i + 1] in (2, 3, 4) and hold_id[i] == hold_id[i + 1] >= 0
                and wrist_ok[i] and wrist_ok[i + 1]):
            W0 = gtsam.Pose3(gtsam.Rot3(WR[i]), gtsam.Point3(*Wt[i]))
            W1 = gtsam.Pose3(gtsam.Rot3(WR[i + 1]), gtsam.Point3(*Wt[i + 1]))
            graph.add(gtsam.CustomFactor(in_wrist, [X(i), X(i + 1)], rel_error(W0, W1)))
    # v3 contact factors (hand surface vs object SDF, body frame), only where the hand holds the object
    contact_stats = dict(frames=0, penPoints=0, sites=0)
    if 'sdf_grid' in z.files and 'hand_points' in z.files:
        sdf = SDF(z)
        HP, HV = z['hand_points'], z['hand_valid']
        site_anchor, touch = z['site_anchor'], z['touch_state']
        hconf = get('hand_confidence', np.ones(n))
        pen_noise = gtsam.noiseModel.Isotropic.Sigma(1, cfg['pen_sigma_m'])
        con_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(cfg['contact_huber']),
                                                   gtsam.noiseModel.Isotropic.Sigma(1, cfg['contact_sigma_m']))

        def body(pose, P):
            return (P - np.asarray(pose.translation())) @ pose.rotation().matrix()

        def make(P, kind):
            def fn(this, values, jacobians):
                def res(pose):
                    d = sdf(body(pose, P))
                    return np.array([max(0., -d.min())]) if kind == 'pen' else np.array([np.min(np.abs(d))])
                pose = values.atPose3(this.keys()[0])
                e = res(pose)
                if jacobians is not None:
                    J = np.zeros((1, 6), order='F')
                    for k in range(6):
                        dd = np.zeros(6); dd[k] = 1e-5
                        J[:, k] = (res(pose.retract(dd)) - e) / 1e-5
                    jacobians[0] = J
                return e
            return fn
        for i in range(n):
            if mode[i] not in (2, 3, 4) or not HV[i].any() or hconf[i] <= 0:
                continue
            w_ = max(float(hconf[i]), .2)          # 03 surface confidence widens the factors of a doubtful hand
            pen_noise = gtsam.noiseModel.Isotropic.Sigma(1, cfg['pen_sigma_m'] / w_)
            con_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(cfg['contact_huber']),
                                                       gtsam.noiseModel.Isotropic.Sigma(1, cfg['contact_sigma_m'] / w_))
            p0 = init.atPose3(X(i))
            P = HP[i][HV[i]]
            d0 = sdf(body(p0, P))
            near = np.argsort(d0)[:cfg['max_pen_points']]
            near = near[d0[near] < cfg['pen_select_m']]
            used = False
            for j in near:      # one-sided: each nearby hand point stays out of the material
                graph.add(gtsam.CustomFactor(pen_noise, [X(i)], make(P[j:j + 1], 'pen')))
                contact_stats['penPoints'] += 1
                used = True
            tprob = z['touch_prob'] if 'touch_prob' in z.files else (touch == 1).astype(float)
            for s in np.flatnonzero(touch[i] == 1):   # state -1 (uncertain) and 0 add no contact constraint
                idx = site_anchor[s]
                idx = idx[(idx >= 0)]
                idx = idx[HV[i][idx]]
                if len(idx):
                    p_ = float(np.clip(tprob[i][s], .2, 1.))    # weighted by the 03 contact probability
                    cn = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(cfg['contact_huber']),
                                                        gtsam.noiseModel.Isotropic.Sigma(1, cfg['contact_sigma_m'] / w_ / p_ ** .5))
                    graph.add(gtsam.CustomFactor(cn, [X(i)], make(HP[i][idx], 'contact')))
                    contact_stats['sites'] += 1
                    used = True
            contact_stats['frames'] += int(used)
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
    # Optional EXO (monocular, 02 s02_exo_constraint): the cup centre lies on the EXO ray through the visible-mask
    # centroid. Only the 2 components perpendicular to the ray are constrained (no depth, no tilt); sigma = range x
    # sigma_rad, widened by exo_scale where the head cams measured (EXO then only a weak lateral check).
    exo_stats = dict(frames=0)
    if 'exo_valid' in z.files:
        o = np.asarray(z['exo_origin'], float)
        for i in np.flatnonzero(z['exo_valid']):
            d = np.asarray(z['exo_dir'][i], float)
            d = d / np.linalg.norm(d)
            u = np.cross(d, [0., 0., 1.]) if abs(d[2]) < .9 else np.cross(d, [1., 0., 0.])
            u /= np.linalg.norm(u)
            B = np.stack([u, np.cross(d, u)], 1)          # 3 x 2, perpendicular to the ray
            rng = max(float(np.linalg.norm(np.asarray(init.atPose3(X(int(i))).translation()) - o)), .05)
            sig = rng * float(z['exo_sigma_rad'][i]) * float(z['exo_scale'][i])
            noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(cfg['meas_huber']),
                                                   gtsam.noiseModel.Isotropic.Sigma(2, sig))

            def exo_err(this, values, jacobians, B=B):
                p = values.atPose3(this.keys()[0])
                e = B.T @ (np.asarray(p.translation()) - o)
                if jacobians is not None:
                    J = np.zeros((2, 6), order='F')
                    J[:, 3:] = B.T @ p.rotation().matrix()      # tangent translation is in the body frame
                    jacobians[0] = J
                return e
            graph.add(gtsam.CustomFactor(noise, [X(int(i))], exo_err))
            exo_stats['frames'] += 1
        contact_stats['exo'] = exo_stats
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(100)
    result = gtsam.LevenbergMarquardtOptimizer(graph, init, params).optimize()
    marg = gtsam.Marginals(graph, result)
    Cs, As, sp, so = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    for i in range(n):
        p = result.atPose3(X(i))
        Cs[i] = p.translation()
        As[i] = p.rotation().matrix()[:, 2]
        cov = marg.marginalCovariance(X(i))
        R = p.rotation().matrix()
        Pt = R @ cov[3:, 3:] @ R.T        # tangent translation is in the body frame
        sp[i] = float(np.sqrt(np.trace(Pt)))
        so[i] = float(np.degrees(np.sqrt(cov[0, 0] + cov[1, 1])))
    grips = {str(h): dict(R=result.atPose3(G(h)).rotation().matrix().tolist(), t=list(result.atPose3(G(h)).translation()))
             for h in grip_init}
    Rs = np.stack([result.atPose3(X(i)).rotation().matrix() for i in range(n)])
    np.savez(a.output, centers=Cs, axes=As, rots=Rs, pos_sigma_m=sp, ori_sigma_deg=so,
             error_before=graph.error(init), error_after=graph.error(result), grips=json.dumps(grips),
             factors=graph.size(), contact_stats=json.dumps(contact_stats), grip_source=json.dumps({str(k): v for k, v in grip_source.items()}))
    print(json.dumps(dict(n=n, measurements=int(meas_ok.sum()), holds=len(grip_init), factors=int(graph.size()),
                          contact=contact_stats, gripSource=grip_source,
                          error_before=float(graph.error(init)), error_after=float(graph.error(result)))))


if __name__ == '__main__':
    main()
