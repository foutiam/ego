"""Reusable component dependencies, independent of selectable method names."""
PACKAGES = {
    'recording_inputs': (),
    'visual_observations': ('recording_inputs',),
    'v5_joint_candidate': ('visual_observations',),
    'v5_forward_candidate': ('visual_observations',),
    'contact_rigid_candidate': ('v5_forward_candidate', 'recording_inputs'),
    'emf_hand_fit': ('recording_inputs',),
    'source_feature_motion': ('recording_inputs',),
    'conditional_motion_reference': ('recording_inputs',),
    'bounded_contact_repair': ('source_feature_motion',),
    'cem_physics_search': ('bounded_contact_repair',),
    'local_dynamics_proxy': ('cem_physics_search',),
    # Current 02 on registered segments (scripts/workflow_02_seg.run_segment, one row per layer; dependencies are the
    # registry rows' segDependsOn, checked by test_compute_packages). recording_inputs is the 01 delivery
    # (images / camera / model / handSamples / touch) that every layer reads.
    'object_perception_base_02': ('recording_inputs',),                       # layer 1, manifest-02-base-30hz.json
    'scene_support_base_02': ('object_perception_base_02',),                  # layer 2, manifest-08-support-base-30hz.json
    'object_pose_measure_02': ('object_perception_base_02', 'scene_support_base_02'),   # manifest-02-pose-measure-30hz.json
    's4_touch_v3_track': ('object_perception_base_02', 'scene_support_base_02', 'object_pose_measure_02'),
                                                                              # S4 + touch v3, manifest-s4-touch-v3-30hz.json
    'object_evidence_02': ('object_perception_base_02', 'scene_support_base_02', 'object_pose_measure_02'),
}
# The run_segment method that writes each current-02 package (its registry row).
SEG02_PACKAGE_METHODS = {
    'object_perception_base_02': 'object_perception_base',
    'scene_support_base_02': 'scene_support_02_base',
    'object_pose_measure_02': 'object_pose_measure_02',
    's4_touch_v3_track': 'object_contact_s4_touch_v3',
    'object_evidence_02': 'object_evidence_02',
}
METHOD_PACKAGES = {
    'human_sdk': ('recording_inputs',),
    'human_emf': ('emf_hand_fit',),
    'object_contact_s4_touch_v3': ('s4_touch_v3_track',),
    'object_evidence_02': ('object_evidence_02',),
    'object_v5_posterior': ('v5_joint_candidate',),
    'object_v5_forward': ('v5_forward_candidate',),
    'object_generic_contact_motion': ('contact_rigid_candidate',),
    'pipeline_physics_r3f': ('source_feature_motion',),
    'pipeline_physics_contact': ('bounded_contact_repair',),
    'pipeline_complete_motion': ('conditional_motion_reference',),
    'pipeline_physics_cem': ('cem_physics_search',),
    'pipeline_physics_world_model': ('local_dynamics_proxy',),
}
# This is an explicit legacy executor capability, not a dependency on the
# selectable V5 method. Its bundled outputs are reported until it is split.
EXECUTORS = {
    'object_v5_posterior': ('recording_inputs', 'visual_observations', 'v5_joint_candidate', 'v5_forward_candidate'),
    'object_v5_forward': ('v5_forward_candidate',),
    'object_generic_contact_motion': ('contact_rigid_candidate',),
    'human_emf': ('emf_hand_fit',),
    'pipeline_physics_r3f': ('source_feature_motion',),
    'pipeline_physics_contact': ('bounded_contact_repair',),
    'pipeline_complete_motion': ('conditional_motion_reference',),
    'pipeline_physics_cem': ('cem_physics_search',),
    'pipeline_physics_world_model': ('local_dynamics_proxy',),
}


def closure(packages):
    ordered = []
    def visit(package):
        if package not in PACKAGES:raise ValueError('Unknown compute package: '+package)
        for parent in PACKAGES[package]:visit(parent)
        if package not in ordered:ordered.append(package)
    for package in packages:visit(package)
    return ordered


def component_plan(methods):
    consumers = {}
    for method in dict.fromkeys(methods):
        if method not in METHOD_PACKAGES:raise ValueError('Unknown method package contract: '+method)
        for package in closure(METHOD_PACKAGES[method]):consumers.setdefault(package, []).append(method)
    return [dict(packageId=p, dependsOn=list(PACKAGES[p]), consumers=users) for p, users in consumers.items()]


def removal_plan(method, enabled_methods, manifests=()):
    """Only unreferenced owned outputs may be deleted; unknown ownership stays."""
    if method not in METHOD_PACKAGES:raise ValueError('Unknown method')
    remaining=[m for m in enabled_methods if m != method]
    needed={r['packageId'] for r in component_plan(remaining)}
    for manifest in manifests:
        if any(consumer != method for consumer in manifest.get('consumers', [])) or manifest.get('activeJob'):
            needed.update(closure(manifest.get('packageIds', [])))
    owned=set(closure(METHOD_PACKAGES[method]))
    removable=owned-needed-{'recording_inputs'}
    protected_files=set()
    candidates=set()
    for manifest in manifests:
        packages=set(manifest.get('packageIds', []))
        files=set(manifest.get('files', []))
        if not packages or packages & (needed | {'recording_inputs'}) or manifest.get('protected', False):
            protected_files.update(files)
        elif packages <= removable:
            candidates.update(files)
        else:
            protected_files.update(files)
    return dict(method=method, removePackages=sorted(removable), retainPackages=sorted(owned & (needed | {'recording_inputs'})),
        deleteFiles=sorted(candidates-protected_files), protectedFiles=sorted(protected_files),
        remainingMethods=remaining)
