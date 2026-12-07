"""Mission split (no PyTorch import, so worker processes stay light). models/tracking_common re-exports these."""
TRAIN = ["area1_mission", "area1_mideast_s11", "area1_midwest_s12", "area1_south_s13",
         "area5_a_s21", "area5_b_s22", "area5_c_s23", "area5_d_s24", "area5_e_s25",
         # nobody at 60% of the stops: many more real "empty building" episodes for the presence network
         "area1_mideast_s51", "area1_midwest_s52", "area1_south_s53",
         "area5_a_s54", "area5_b_s55", "area5_c_s56", "area5_e_s57",
         # the Tx (laptop) away from the window centre: the networks must not expect it in the middle
         "area1_mideast_t61", "area1_midwest_t62", "area1_south_t63", "area5_a_t65", "area5_b_t66",
         "area5_c_t67", "area5_d_t68", "area5_e_t69", "area1_south_t70",
         # three more buildings (S3DIS Area_2, 3, 4), randomised walls, Tx, walks and noise: against domain shift
         "area2_d200", "area2_d201", "area2_d202", "area2_d203", "area3_d210", "area3_d211",
         "area3_d212", "area4_d220", "area4_d221", "area4_d222", "area4_d223", "area2_e250",
         "area2_e251", "area2_e252", "area2_e253", "area3_e260", "area3_e261", "area3_e262",
         "area4_e270", "area4_e271", "area4_e272", "area4_e273"]
# procedural buildings (simulation/procedural_building.py), 24 random floor plans
PROCEDURAL = [f"proc_p{i:02d}" for i in range(1, 25)]
# second set (5 Dec, night): cluttered, irregular rooms (L-shapes, columns, many small objects), more empty stops
PROCEDURAL2 = [f"proc_p{i:02d}" for i in range(25, 49)]
VALIDATION = ["area1_mission_s2", "area1_south_v41", "area5_d_v42", "area2_v204", "area3_v213", "area4_v224"]
TEST = ["area1_north_s3", "area5_test_s31", "area5_test_t71",
        # benchmark additions: the same two held-out windows, other walks and Tx positions
        "area1_north_t81", "area5_test_t83", "area1_north_t82", "area5_test_s84"]
UNSEEN = ["area6_a_u91", "area6_b_u92", "area6_c_u93", "area6_d_u94"]
