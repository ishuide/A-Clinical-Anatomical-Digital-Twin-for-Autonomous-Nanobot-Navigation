from cardio_env.anatomy.vessel_graph import VascularGraph
import numpy as np

def create_basic_heart():
    """
    Creates a functional heart model with RA, RV, LA, LV, Valves, and Septum.
    """
    vg = VascularGraph()
    
    # --- CHAMBER NODES (Anatomical Positions) ---
    # Right Side (Venous) - Pulsating 1
    ra_center = vg.add_node([20, 50, 0], "RA_center", "RA")
    rv_center = vg.add_node([25, 20, 5], "RV_center", "RV")
    
    # Left Side (Arterial) - Pulsating 2
    la_center = vg.add_node([60, 50, -5], "LA_center", "LA")
    lv_center = vg.add_node([70, 20, 0], "LV_center", "LV")
    
    # --- SEPTUM (Dividing Wall) ---
    # Interventricular Septum (IVS)
    ivs_top = vg.add_node([45, 40, 2], "IVS_Top", "Septum")
    ivs_bottom = vg.add_node([48, 10, 2], "IVS_Bottom", "Septum")
    vg.add_vessel(ivs_top, ivs_bottom, radius=5, flow_velocity=0, chamber_id="Septum", edge_type="Wall")
    
    # Interatrial Septum (IAS)
    ias_top = vg.add_node([40, 70, -2], "IAS_Top", "Septum")
    vg.add_vessel(ias_top, ivs_top, radius=4, flow_velocity=0, chamber_id="Septum", edge_type="Wall")

    # --- MAJOR VESSELS ---
    svc = vg.add_node([20, 90, 0], "SVC", "Vein")
    ivc = vg.add_node([20, 0, -5], "IVC", "Vein")
    pa_exit = vg.add_node([40, 45, 15], "Pulmonary_Artery", "Artery")
    pv_in = vg.add_node([80, 50, -10], "Pulmonary_Vein", "Vein")
    aorta_base = vg.add_node([55, 40, 20], "Aorta_Base", "Artery")

    # --- CONNECTIONS & VALVES ---
    
    # RA Inflow
    vg.add_vessel(svc, ra_center, radius=12, flow_velocity=0.2, chamber_id="RA", edge_type="Vein")
    vg.add_vessel(ivc, ra_center, radius=12, flow_velocity=0.2, chamber_id="RA", edge_type="Vein")
    
    # Tricuspid Valve (RA -> RV)
    vg.add_vessel(ra_center, rv_center, radius=22, flow_velocity=0.4, 
                  chamber_id="Valve", edge_type="Valve", is_valve=True)
    
    # Pulmonary Valve (RV -> PA)
    vg.add_vessel(rv_center, pa_exit, radius=16, flow_velocity=0.5, 
                  control_points=[[35, 35, 12]], chamber_id="Valve", edge_type="Valve", is_valve=True)
    
    # LA Inflow
    vg.add_vessel(pv_in, la_center, radius=14, flow_velocity=0.3, chamber_id="LA", edge_type="Vein")
    
    # Mitral Valve (LA -> LV)
    vg.add_vessel(la_center, lv_center, radius=26, flow_velocity=0.6, 
                  chamber_id="Valve", edge_type="Valve", is_valve=True)
    
    # Aortic Valve (LV -> Aorta)
    vg.add_vessel(lv_center, aorta_base, radius=18, flow_velocity=0.8, 
                  control_points=[[62, 35, 15]], chamber_id="Valve", edge_type="Valve", is_valve=True)
    
    # Aorta Arch
    aorta_arch = vg.add_node([50, 85, 25], "Aorta_Arch", "Artery")
    vg.add_vessel(aorta_base, aorta_arch, radius=16, flow_velocity=1.0,
                  control_points=[[52, 70, 28]], chamber_id="Aorta", edge_type="Artery")
    
    # --- CORONARY ARTERIES (LCA & RCA) ---
    # Left Coronary Artery (LCA) - Branches to LAD and Circumflex
    lca_main = vg.add_node([65, 38, 18], "LCA_Main", "Artery")
    vg.add_vessel(aorta_base, lca_main, radius=4, flow_velocity=0.3,
                  chamber_id="LCA", edge_type="Artery")
    
    lad_distal = vg.add_node([75, 10, -5], "LAD_Distal", "Artery") # Left Anterior Descending
    vg.add_vessel(lca_main, lad_distal, radius=3, flow_velocity=0.25,
                  control_points=[[72, 25, 5]], chamber_id="LCA", edge_type="Artery")

    # Right Coronary Artery (RCA)
    rca_main = vg.add_node([35, 38, 18], "RCA_Main", "Artery")
    vg.add_vessel(aorta_base, rca_main, radius=4, flow_velocity=0.3,
                  chamber_id="RCA", edge_type="Artery")
    
    rca_distal = vg.add_node([15, 20, -2], "RCA_Distal", "Artery")
    vg.add_vessel(rca_main, rca_distal, radius=3, flow_velocity=0.25,
                  control_points=[[25, 30, 8]], chamber_id="RCA", edge_type="Artery")
    
    return vg
