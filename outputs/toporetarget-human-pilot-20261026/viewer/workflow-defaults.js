/* User-selected defaults for the active E workbench. */
// A track filled in here (not given in the URL) is marked: on registered seg- segments review.js replaces it with the
// registry's 02 default (2026-11-30); other clips keep it.
(function(){const u=new URL(location.href),d={clip:'normal-1',stage:'input',track:'object_contact_v6_fused',skeleton:'human_emf',sourceMethod:'bounded_source_repair'};window.WORKFLOW_DEFAULT_TRACK=!u.searchParams.has('track');for(const [k,v]of Object.entries(d))if(!u.searchParams.has(k))u.searchParams.set(k,v);history.replaceState(null,'',u.href);})();
