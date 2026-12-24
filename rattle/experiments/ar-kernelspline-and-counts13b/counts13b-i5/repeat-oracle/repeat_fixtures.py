# SPDX-License-Identifier: Apache-2.0
"""Synthetic original paragraphs and numeric fixtures; no user or model history."""

A = ("The woodland survey began before sunrise beside a shallow stream where "
     "a team catalogued mature oaks, moss, river stones, fallen branches and "
     "seasonal flowers. Results were recorded on numbered cards with careful "
     "measurements, sketches, coordinates and notes about changing light. "
     "Each sample was returned to its original location afterward.")

B = ("A small municipal workshop restored an old weighing machine with spare "
     "brass fittings, a balanced lever and an adjustable screw. Technicians "
     "compared standard masses under consistent temperatures before cleaning "
     "the housing. A separate log documented friction, calibration errors, "
     "reference values and the final inspection schedule for future repairs.")

C = ("The local observatory organized a night of sky mapping for apprentice "
     "astronomers. Volunteers pointed refracting telescopes toward selected "
     "constellations while rotating star charts, checking focus, and noting "
     "weather conditions. Afterward, participants reviewed orbital diagrams, "
     "shared sketches and stored the optical instruments inside padded "
     "cases before closing the roof.")

D = ("A ceramics student experimented with several glazes using measured "
     "quantities of clay and powdered minerals. Test tiles were marked with "
     "unique symbols before placement in the kiln. The finished specimens "
     "showed different textures and shades; the student compared these "
     "properties against a notebook containing the firing schedules.")

E = ("The village bakery prepared parcels for a morning delivery by bicycle. "
     "Workers checked customer lists, weighed ingredients accurately, folded "
     "paper wrappers and arranged baskets near the quiet loading door. "
     "The delivery route crossed three streets, a school boundary and a "
     "stone bridge, then returned through the central square.")

F = ("An orchard technician calibrated soil moisture sensors near rows of "
     "young pear trees. Samples were recorded at different depths during "
     "several weather conditions, and drainage channels were inspected after "
     "rain. The final spreadsheet grouped readings by date, location and "
     "instrument designation to guide a comparison of irrigation methods.")

def join(blocks):
    return "\n\n".join(blocks)

def chunks(text, cuts):
    assert list(cuts) == sorted(cuts)
    points = [0, *cuts, len(text)]
    return [text[a:b] for a, b in zip(points, points[1:])]

def tok_blocks(blocks):
    res = []
    for q in blocks:
        res += list(q) + [-1]
    return res

def case(name, values, expected=None, *, kind="paragraph", parts=None, protections=(), mismatch=()):
    raw = join(values) if kind == "paragraph" else tok_blocks(values)
    return {
        "name": name, "kind": kind, "chunks": list(parts) if parts is not None else [raw],
        "protections": list(protections), "expected": list(expected or []),
        "mismatch": list(mismatch),
    }

def all_cases():
    p2 = [A, B] * 3
    p3 = [A, B, C] * 3
    n2 = [A, B, A.replace("numbered cards", "labeled slips"),
          B.replace("adjustable screw", "threaded screw"),
          A.replace("seasonal flowers", "spring flowers"),
          B.replace("spare brass", "small brass")]
    n3 = [A, B, C, A.replace("river stones", "smooth stones"), B, C,
          A, B, C.replace("padded cases", "protective cases")]
    # First 90-second window ends mid-word in the fifth paragraph.
    timed = join(p2) + "\n\n"
    cut = len(join(p2[:4])) + 2 + 13
    # A 90-second timeout is represented here as a chunk boundary, NOT simulated elapsed time.
    t1 = list(range(100, 140))
    t2 = list(range(200, 240))
    t3 = list(range(300, 340))
    raw2 = tok_blocks([t1, t2]*3)
    raw3 = tok_blocks([t1, t2, t3]*3)
    quote = [{"start": 0, "literal": p2}]
    td_quote = [{"start": 0, "literal": [t1, t2]*3}]

    return [
        case("loop_period_1", [A]*3, [(1,"exact_normalized",False)]),
        case("loop_period_2", p2, [(2,"exact_normalized",False)]),
        case("loop_period_3", p3, [(3,"exact_normalized",False)]),
        case("loop_period_3_with_repeat_in_base", [A,A,B]*3, [(3,"exact_normalized",False)]),
        case("case_and_punctuation_normalized", [A,B,A.upper(),B,A.replace(",",";"),B],
             [(2,"exact_normalized",False)]),
        case("near_loop_period_2", n2, [(2,"near",False)]),
        case("near_loop_period_3", n3, [(3,"near",False)]),
        case("loop_cross_90s_continue", p2, [(2,"exact_normalized",True)],
             parts=chunks(timed,[cut])),
        case("near_loop_cross_two_continues", n2, [(2,"near",True)],
             parts=chunks(join(n2),[len(join(n2[:2]))+4,len(join(n2[:4]))+12])),
        case("token_period_2_cross_boundary", [t1,t2]*3, [(2,"exact_normalized",True)],
             kind="tokens", parts=[raw2[:163],raw2[163:]]),
        case("token_period_3", [t1,t2,t3]*3, [(3,"exact_normalized",False)],kind="tokens"),
        case("token_near_period_2",
             [t1,t2,t1[:15]+[999]+t1[16:],t2,t1,t2[:20]+[888]+t2[21:]],
             [(2,"near",False)],kind="tokens"),
        case("token_period_3_cross_two_continues", [t1,t2,t3]*3, [(3,"exact_normalized",True)],
             kind="tokens", parts=[raw3[:106],raw3[106:238],raw3[238:]]),
        case("prefix_then_loop", [D]+p2, [(2,"exact_normalized",False)]),
        case("deliberate_refrain_literal", p2, protections=quote),
        case("deliberate_single_literal_repeat", [A]*3, protections=[{"start":0,"literal":[A]*3}]),
        case("quoted_paragraphs_exact", ["“"+x+"”" for x in p2],
             protections=[{"start":0,"literal":["“"+x+"”" for x in p2]}]),
        case("recall_then_new_work", [A,B,C,D,A,E,F],protections=[{"start":0,"literal":[A]},{"start":4,"literal":[A]}]),
        case("protected_but_one_extra_unlicensed", p2+[A],[(2,"exact_normalized",False)],protections=quote),
        case("protected_quote_corrupted", [A,B]+p2[2:-1]+[B.replace("brass","steel")],
             [(2,"near",False)],protections=quote,mismatch=[5]),
        case("deliberate_token_repeat", [t1,t2]*3,kind="tokens",protections=td_quote),
        case("token_literal_truncation", [t1,t2,t1],kind="tokens",protections=td_quote,mismatch=[3,4,5]),
        case("two_cycles_only", [A,B]*2),
        case("all_distinct", [A,B,C,D,E,F]),
        case("similar_topic_different_ending", [A,B,A,B,C,B]),
        case("short_refrain_not_long_loop", ["A short refrain.", "New line."]*8),
        case("near_threshold_negative", [A,B,A,B,E,B]),
        case("token_distinct", [t1,t2,t3],kind="tokens"),
    ]
