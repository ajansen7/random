// Tattle Phone Lite enclosure: a parametric OpenSCAD model
//
// All shared dimensions come from layout.scad, which hardware/layout.py generates.
// Change the numbers there, run `python3 hardware/layout.py`, and the case, the
// buttons and the KiCad board outline stay in sync.
//
// Pick a part with -D part="..." (or edit the default below):
//   closed       the finished phone (default)
//   back_view    the finished phone seen from the back (battery door)
//   assembly     everything in place, front shell see-through
//   exploded     parts spread out along z
//   front        front shell                    (print face-down)
//   back         back shell                     (print back-down)
//   door         battery door                   (print outside-face down, as exported)
//   cap_tattle / cap_call / cap_hangup   button caps (exported upside down: print as-is,
//                                        translucent filament, no supports)
//   insert_test  six test holes 3.2-3.7 mm for sizing INSERT_D to your heat-set inserts
//   speaker_cup  sealed back box for the speaker (print as-is)
//   pcb          2D board outline + holes, for DXF export to KiCad

include <layout.scad>

part = "closed";
print_orient = false;      // the Makefile sets true for STL export

$fn = $preview ? 40 : 72;

// ------------------------------------------------------------ tunables
CAP_CLEAR   = 0.4;         // cap-to-hole gap, per side
CAP_PROUD   = 2.5;         // how far caps stand out of the front face
CAP_FLANGE  = 1.8;         // cap flange overhang under the front wall, per side
CAP_BOT     = PCB_FRONT_Z + SWITCH_H + 0.05;   // cap rests on the switch stem
INSERT_D    = 3.7;         // M2.5 heat-set insert hole: CNC Kitchen "M2.5 Standard" (M2.5 x 4.0).
INSERT_L    = 4.6;         // Other brands: use their recommended hole, depth >= insert + 0.5.
                           // Not sure? Print part="insert_test" (holes 3.2-3.7 mm) and use the
                           // size that grips your inserts.
SCREW_LEN   = 12;          // case screws, M2.5, from the back; counterbores are sized so this
SCREW_BITE  = 3.5;         //   length reaches SCREW_BITE into the front-shell inserts
                           // Door: 1x M2.5 x 6-8 countersunk.
SCREW_D     = 2.9;
SCREW_HEAD_D= 4.6;         // M2.5 socket/pan head (4.5-5.0); seats on the counterbore's cone
SCREW_SEAT_Z = PCB_FRONT_Z + SCREW_BITE - SCREW_LEN;   // where the screw head sits
SCREW_CB_D  = 5.8;         // counterbore for the head (room for a driver too). Its top is a
                           // 45-degree cone (prints without support); the head seats on the
                           // cone where it is SCREW_HEAD_D wide, at SCREW_SEAT_Z.
LIP_T       = 1.2;         // alignment lip: the inner part of the back shell's wall, standing up
LIP_H       = 2.0;         //   above the split line into a matching groove in the front shell
LIP_CLR     = 0.05;        // groove clearance around the lip (0.2, then 0.1, still felt loose)
USBC_OVERMOLD = [13.5, 8.0];   // pocket for the cable's plastic plug body, cut right up to the
                                // receptacle so any cable whose plug body fits seats fully
SLIDE_SLOT  = [7.5, 3.4];  // recessed: push with a fingernail or pen tip (toddler-resistant)
SLIDE_Z     = PCB_BACK_Z - 1.4;
// Battery door, v2 (after the first print): the door is a flat plate that drops into a
// recess in the back shell and rests on a ledge all the way round; the 3xAA holder lives
// inside the case on that ledge (not on the door). Top end: a tongue tucks into a slot.
// Bottom end: one countersunk M2.5 screw into an insert in a boss.
DOOR_T      = 1.85;        // door plate thickness = recess depth (flush)
DOOR_FIT    = 0.15;        // recess clearance per side (0.4 let the old door flop around)
DOOR_SCREW_Y = DOOR_Y0 + 3.0;
// Far end of the door: an L-shaped hook. A riser comes up through the opening just past the
// battery holder; a flap on top reaches over the inside of the case past the opening's edge.
// Put that end in first, at an angle, slide it up, swing the door down, fit the screw.
// The flap's underside is 45 degrees (prints without support); it clears the inside edge
// of the opening by HOOK_CLR.
DOOR_LEDGE_FAR = 1.8;      // ledge left under the door's far end
OPEN_FAR    = DOOR_Y1 - DOOR_LEDGE_FAR;   // far edge of the through-opening
HOOK_W      = 24;
HOOK_T      = 1.8;         // riser thickness
HOOK_GAP    = 0.6;         // riser to the opening's far edge
HOOK_TOP    = WALL + 2.6;  // top of the flap (inside the case)
HOOK_CLR    = 0.15;
CUP_FIT     = 0.05;        // speaker cup over its ring: diametral clearance (~press fit)
BATT_OPENING_W = BATT_HOLDER[0] - 3;   // through-hole: the cells come out here; the holder's
OPEN_NEAR   = BATT_HOLDER[3] - BATT_HOLDER[1] / 2 + 1.5;   // rim rests on the ledge on three
                                // sides; at the far end the opening runs on to make room for
                                // the door's hook
BATT_FRAME_H = 3.0;        // locating frame around the holder, inside the case
BATT_FIT    = 0.3;
FONT        = "Liberation Sans:style=Bold";

INNER_FRONT = INNER_FRONT_Z;
BTN_COLORS  = ["yellow", "limegreen", "red"];

// ------------------------------------------------------------ basic shapes
function cx(y) = (CASE_W_BOTTOM/2 - CORNER_R) +
                 ((CASE_W_TOP - CASE_W_BOTTOM)/2) * (y - CORNER_R) / (CASE_LEN - 2*CORNER_R);

// The handset: a hull of rounded corners. inset > 0 gives the same shape shrunk (used
// for the cavity). EDGE_CHAMFER > 0 swaps the front/back face round-overs for 45-degree
// chamfers (cleaner first layers, since both shells print face-down); 0 = all rounded,
// which is what the first test print used and printed acceptably.
EDGE_CHAMFER = 0;
module body(inset = 0) {
    if (EDGE_CHAMFER <= 0) body_round(inset); else body_chamfer(inset);
}
module body_round(inset = 0) {
    r = CORNER_R - inset;
    hull() for (y = [CORNER_R, CASE_LEN - CORNER_R], s = [-1, 1], z = [CORNER_R, CASE_T - CORNER_R])
        translate([s * cx(y), y, z]) sphere(r = r);
}
module body_chamfer(inset = 0) {
    r = CORNER_R - inset;
    c = max(min(EDGE_CHAMFER - inset, r - 0.01), 0.01);   // inner surfaces chamfer less, so the
                                                             // wall stays WALL thick (no inward bulge)
    z0 = inset;  z1 = CASE_T - inset;
    hull() for (y = [CORNER_R, CASE_LEN - CORNER_R], s = [-1, 1])
        translate([s * cx(y), y, 0]) {
            translate([0, 0, z0]) cylinder(r1 = r - c, r2 = r, h = c);
            translate([0, 0, z0 + c]) cylinder(r = r, h = z1 - z0 - 2 * c);
            translate([0, 0, z1 - c]) cylinder(r1 = r, r2 = r - c, h = c);
        }
}

module rrect(w, h, r) { offset(r = r) square([w - 2*r, h - 2*r], center = true); }
module pcb2d() { hull() for (c = PCB_CORNERS) translate(c) circle(r = PCB_CORNER_R); }
module above(z) { translate([-100, -100, z]) cube([200, 500, 100]); }
module below(z) { translate([-100, -100, z - 100]) cube([200, 500, 100]); }

function star_pts(r) = [for (i = [0:9]) let(rr = i % 2 == 0 ? r : r * STAR_INNER, a = 90 + 36 * i)
                        [rr * cos(a), rr * sin(a)]];

// 2D outline of a button's visible top, grown by `grow` (clearance or flange)
module btn2d(shape, size, grow = 0) {
    if (shape == "circle") circle(d = size + 2*grow);
    else if (shape == "square") rrect(size + 2*grow, size + 2*grow, 3 + grow);
    else if (shape == "star") offset(r = 1.2 + grow) offset(delta = -1.2) polygon(star_pts(size/2));
}

// ------------------------------------------------------------ cut-outs through both shells
module shared_cutouts() {
    // USB-C in the bottom end (programming only), with a counterbore for the plug
    translate([USBC_X, -1, USBC_Z]) rotate([-90, 0, 0])
        linear_extrude(1 + PCB_BOTTOM_Y - 0.2) rrect(USBC_OVERMOLD[0], USBC_OVERMOLD[1], 3.0);
    // recessed POWER slide switch, right side
    translate([cx(POWER_SWITCH_Y) + CORNER_R - WALL/2, POWER_SWITCH_Y, SLIDE_Z])
        cube([WALL + 4, SLIDE_SLOT[0], SLIDE_SLOT[1]], center = true);
}

// ------------------------------------------------------------ front shell
module grille_holes() {
    r = 10;
    for (dy = [-6, -3, 0, 3, 6]) {
        half = sqrt(r*r - dy*dy) - 1.5;
        translate([SPEAKER_XY[0], SPEAKER_XY[1] + dy, INNER_FRONT - 1])
            hull() for (sx = [-1, 1]) translate([sx * half, 0, 0]) cylinder(d = 1.8, h = WALL + 2, $fn = 20);
    }
}

module front_features() {
    for (h = MOUNT_HOLES) translate([h[0], h[1], PCB_FRONT_Z]) difference() {
        cylinder(d = 6.5, h = CASE_T - PCB_FRONT_Z - 0.5);
        translate([0, 0, -0.01]) cylinder(d = INSERT_D, h = INSERT_L);
    }
    // speaker locating ring
    translate([SPEAKER_XY[0], SPEAKER_XY[1], INNER_FRONT - 4]) difference() {
        cylinder(d = SPEAKER_D + 0.4 + 3.2, h = 5);
        translate([0, 0, -1]) cylinder(d = SPEAKER_D + 0.4, h = 7);
    }
    // mic duct: front holes -> (foam gasket) -> port hole in the PCB
    // (3 x 1.6 mm holes all open straight into the duct: 1.1 mm holes with blind
    //  ends printed as spaghetti face-down)
    translate([MIC_XY[0], MIC_XY[1], PCB_FRONT_Z + 0.6]) difference() {
        cylinder(d = 8.8, h = CASE_T - PCB_FRONT_Z);
        translate([0, 0, -1]) cylinder(d = 7.0, h = CASE_T);
    }
}

module front_cutouts() {
    for (b = BUTTONS) translate([b[3], b[4], INNER_FRONT - 1])
        linear_extrude(WALL + 2) btn2d(b[1], b[2], CAP_CLEAR);
    grille_holes();
    for (dx = [-2.4, 0, 2.4]) translate([MIC_XY[0] + dx, MIC_XY[1], INNER_FRONT - 1]) cylinder(d = 1.6, h = WALL + 2, $fn = 16);
    top_btn = max([for (b = BUTTONS) b[4] + b[2]/2]);
    translate([0, (top_btn + SPEAKER_XY[1] - SPEAKER_D/2) / 2, CASE_T - 0.6])
        linear_extrude(2) text("TATTLE LINE", size = 4.4, font = FONT, halign = "center", valign = "center");
}

module front_shell() {
    difference() {
        union() {
            intersection() { difference() { body(); body(WALL); } above(SPLIT_Z); }
            intersection() { body(1.0); front_features(); }
        }
        front_cutouts();
        shared_cutouts();
        // groove for the back shell's lip
        intersection() { body(WALL - LIP_T - LIP_CLR); translate([0, 0, SPLIT_Z - 1]) above(0); translate([0, 0, SPLIT_Z + LIP_H + LIP_CLR]) below(0); }
    }
}

// ------------------------------------------------------------ back shell
module door2d(grow = 0) {
    translate([0, (DOOR_Y0 + DOOR_Y1) / 2]) rrect(DOOR_W + 2*grow, DOOR_L + 2*grow, 3 + grow);
}

module lip() {
    difference() {
        // Inside the wall's thickness (not beside it), so it stands on solid wall when printed.
        intersection() { difference() { body(WALL - LIP_T); body(WALL); } translate([0, 0, SPLIT_Z - 0.01]) above(0); translate([0, 0, SPLIT_Z + LIP_H]) below(0); }
        translate([USBC_X - 9, -1, 0]) cube([18, 15, 50]);   // clear the USB-C receptacle
    }
}

module back_features() {
    for (h = MOUNT_HOLES) translate([h[0], h[1], 0]) {
        cylinder(d = 7, h = PCB_BACK_Z);
        cylinder(d = SCREW_CB_D + 3.2, h = SCREW_SEAT_Z + 2.5);   // walls around the counterbore
    }
    // boss for the door screw's insert, on the ledge below the holder
    translate([0, DOOR_SCREW_Y, WALL - 0.01]) linear_extrude(5) rrect(12, 7, 1.5);
    // locating frame for the battery holder (it sits on the ledge around the opening;
    // a strip of foam tape under its rim stops rattles). Gap at the top end for the leads.
    // Three sides only: at the far end the door's hook riser stops the holder.
    translate([0, BATT_HOLDER[3], WALL - 0.01]) linear_extrude(BATT_FRAME_H) difference() {
        rrect(BATT_HOLDER[0] + 2 * BATT_FIT + 2.4, BATT_HOLDER[1] + 2 * BATT_FIT + 2.4, 2);
        rrect(BATT_HOLDER[0] + 2 * BATT_FIT, BATT_HOLDER[1] + 2 * BATT_FIT, 1);
        translate([-50, BATT_HOLDER[1] / 2 - 1]) square([100, 10]);
    }
}

module antenna_nub() {
    x = cx(CASE_LEN - CORNER_R) - 4;
    translate([x, CASE_LEN - 9, 10]) rotate([-90, 0, 0]) {
        cylinder(d1 = 11, d2 = 9.5, h = 22);
        translate([0, 0, 22]) sphere(d = 9.5);
    }
}

module back_shell() {
    difference() {
        union() {
            intersection() { difference() { body(); body(WALL); } below(SPLIT_Z); }
            lip();
            intersection() { body(1.0); back_features(); }
            // antenna: outside only. Trimmed at the inner wall so no stub hangs inside the
            // case (it was an unsupportable overhang over the shell floor).
            difference() { antenna_nub(); body(WALL); }
        }
        for (h = MOUNT_HOLES) translate([h[0], h[1], -1]) {
            cylinder(d = SCREW_D, h = PCB_BACK_Z + 2);
            cylinder(d = SCREW_CB_D, h = SCREW_SEAT_Z + 1 - (SCREW_CB_D - SCREW_HEAD_D) / 2);
            translate([0, 0, SCREW_SEAT_Z + 1 - (SCREW_CB_D - SCREW_HEAD_D) / 2])
                cylinder(d1 = SCREW_CB_D, d2 = SCREW_D, h = (SCREW_CB_D - SCREW_D) / 2);
        }
        // battery door: recess the door drops into (it rests on the ledge left below it) ...
        translate([0, 0, -1]) linear_extrude(1 + DOOR_T) door2d(DOOR_FIT);
        // ... and the smaller through-opening the cells come out of
        translate([0, (OPEN_NEAR + OPEN_FAR) / 2, -1]) linear_extrude(WALL + 2)
            rrect(BATT_OPENING_W, OPEN_FAR - OPEN_NEAR, 2);
        // door screw: clearance through the ledge, insert pressed in from inside (from the top)
        translate([0, DOOR_SCREW_Y, -1]) cylinder(d = SCREW_D, h = WALL + 6);
        translate([0, DOOR_SCREW_Y, WALL + 5 - INSERT_L]) cylinder(d = INSERT_D, h = INSERT_L + 1);
        // finger notch at the screw end, to lift the door once the screw is out
        translate([0, DOOR_Y0 - DOOR_FIT, -1]) scale([1, 0.6, 1]) cylinder(d = 10, h = 1 + DOOR_T + 0.3);
        // USB-C and power switch: both sit just below the split line, so mostly in this shell
        shared_cutouts();
    }
}

// ------------------------------------------------------------ battery door
module door_hook() {
    y2 = OPEN_FAR - HOOK_GAP;          // riser's far face
    y1 = y2 - HOOK_T;
    zu = WALL + HOOK_CLR - HOOK_GAP;   // flap underside where it leaves the riser (45 deg up)
    // profile in (y, z), extruded across x
    rotate([90, 0, 90]) linear_extrude(HOOK_W, center = true) polygon([
        [y1, DOOR_T - 0.01], [y2, DOOR_T - 0.01], [y2, zu],
        [y2 + (HOOK_TOP - zu), HOOK_TOP], [y1, HOOK_TOP]]);
}

// Flat plate, flush in the back, resting on the ledge. Far end: the hook (see door_hook).
// Near end: one countersunk M2.5 x 6-8 screw. Prints outside-face down, no supports.
module door() {
    difference() {
        union() {
            intersection() {   // outer face follows the case back exactly
                linear_extrude(DOOR_T) door2d();
                body();
            }
            door_hook();
        }
        // countersunk screw hole
        translate([0, DOOR_SCREW_Y, -0.01]) {
            cylinder(d = SCREW_D, h = DOOR_T + 1);
            cylinder(d1 = 5.6, d2 = SCREW_D, h = 1.4);
        }
    }
}

// ------------------------------------------------------------ button caps
// Each cap rests on its 12x12 tact switch; a flange under the front wall makes it
// captive once the case is screwed shut. Print in translucent filament: the LEDs
// shine up through holes in the board into it.
module cap(b) {
    shape = b[1]; size = b[2];
    top = CASE_T + CAP_PROUD;
    translate([b[3], b[4], 0]) difference() {
        union() {
            translate([0, 0, CAP_BOT]) linear_extrude(INNER_FRONT - CAP_BOT - 0.3)
                btn2d(shape, size, CAP_FLANGE);
            // body + a 1 mm bevel. A scaled extrude (not hull) so the star keeps its points.
            translate([0, 0, CAP_BOT]) linear_extrude(top - CAP_BOT - 1.0) btn2d(shape, size);
            translate([0, 0, top - 1.0]) linear_extrude(1.0, scale = (size - 2) / size) btn2d(shape, size);
        }
        // shallow icons
        translate([0, 0, top - 0.6]) linear_extrude(1) {
            if (shape == "circle") handset2d(-30);
            if (shape == "square") handset2d(150);
        }
        // hollow underside: lighter, lets the LED light in, stem sits in the middle
        translate([0, 0, CAP_BOT - 0.01]) linear_extrude(top - CAP_BOT - 3.0)
            btn2d(shape, size, -2.0);
    }
    // centre post down onto the switch stem
    translate([b[3], b[4], CAP_BOT]) cylinder(d = 5, h = top - CAP_BOT - 2.0);
}

// Caps print upside down (top face on the bed): the hollow underside then faces up, so
// nothing needs support; only the 1.8 mm flange overhangs, which prints fine.
module cap_print(b) {
    translate([0, 0, CASE_T + CAP_PROUD]) rotate([180, 0, 0]) translate([-b[3], -b[4], 0]) cap(b);
}

module handset2d(rot) {
    rotate(rot) {
        hull() { translate([-5, 0]) circle(d = 3.4); translate([5, 0]) circle(d = 3.4); }
        for (s = [-1, 1]) translate([s * 5.6, -1.6]) rrect(4.2, 3.4, 1.2);
    }
}

// ------------------------------------------------------------ speaker back box
module speaker_cup() {
    ring_od = SPEAKER_D + 0.4 + 3.2;
    h = 10;
    translate([SPEAKER_XY[0], SPEAKER_XY[1], INNER_FRONT - 4 + 3 - h]) difference() {
        cylinder(d = ring_od + CUP_FIT + 3.2, h = h);
        translate([0, 0, 1.6]) cylinder(d = ring_od + CUP_FIT, h = h);
        translate([0, -ring_od/2 + 2, 4]) rotate([90, 0, 0]) cylinder(d = 3, h = 10);  // wire hole
    }
}

// ------------------------------------------------------------ insert test block
// Six posts like the case's, holes 3.2 ... 3.7 mm (labelled 32 ... 37). Press an insert into
// each; set INSERT_D to the one that goes in cleanly and grips.
module insert_test() {
    ds = [3.2, 3.3, 3.4, 3.5, 3.6, 3.7];
    difference() {
        union() {
            translate([-2, -6, 0]) cube([len(ds) * 9 + 4, 18, 2]);
            for (i = [0 : len(ds) - 1]) translate([i * 9 + 4.5, 0, 0]) cylinder(d = 6.5, h = INSERT_L + 2);
        }
        for (i = [0 : len(ds) - 1]) translate([i * 9 + 4.5, 0, 2]) cylinder(d = ds[i], h = INSERT_L + 1);
        for (i = [0 : len(ds) - 1]) translate([i * 9 + 4.5, 7, 1.4]) linear_extrude(1)
            text(str(round(ds[i] * 10)), size = 3.2, font = FONT, halign = "center", valign = "center");
    }
}

// ------------------------------------------------------------ dummies for the assembly view
module pcb_dummy() {
    color("darkgreen") translate([0, 0, PCB_BACK_Z]) linear_extrude(PCB_T) difference() {
        pcb2d();
        for (h = MOUNT_HOLES) translate(h) circle(d = MOUNT_HOLE_D);
    }
    color("silver") translate([0, PCB_TOP_Y - ESP32_MODULE[1]/2, PCB_BACK_Z - 3.1])
        linear_extrude(3.1) square([ESP32_MODULE[0], ESP32_MODULE[1]], center = true);
    color("dimgray") for (b = BUTTONS) translate([b[3], b[4], PCB_FRONT_Z]) {
        linear_extrude(3.6) square(SWITCH_W, center = true);
        cylinder(d = 6.6, h = SWITCH_H);
    }
    color("red") for (l = LEDS) translate([l[0], l[1], PCB_BACK_Z - 0.5]) cube([1.6, 3.2, 1], center = true);
    color("silver") translate([USBC_X, PCB_BOTTOM_Y + 3.6, USBC_Z]) cube([8.9, 7.3, 3.2], center = true);
}
module battery_dummy() {
    color("royalblue") translate([0, BATT_HOLDER[3], BATT_FLOOR_Z]) {
        translate([0, 0, BATT_HOLDER[2]/2]) cube([BATT_HOLDER[0], BATT_HOLDER[1], BATT_HOLDER[2]], center = true);
    }
    color("silver") for (i = [-1, 0, 1]) translate([i * 14.6, BATT_HOLDER[3], BATT_FLOOR_Z + 1.2 + 7.25])
        rotate([90, 0, 0]) cylinder(d = 14.5, h = 50.5, center = true);
}
module speaker_dummy() {
    color("black") translate([SPEAKER_XY[0], SPEAKER_XY[1], INNER_FRONT - 5]) cylinder(d = SPEAKER_D, h = 5);
}

module pcb_outline_2d() {
    difference() {
        pcb2d();
        for (h = MOUNT_HOLES) translate(h) circle(d = MOUNT_HOLE_D);
    }
}

// ------------------------------------------------------------ part selector
SHELL_COLOR = "skyblue";            // preview only: the real colour is your filament
DOOR_COLOR  = [0.45, 0.72, 0.85];   // battery door (a touch darker so it reads as a separate part)

module caps_colored() { for (i = [0 : len(BUTTONS) - 1]) color(BTN_COLORS[i]) cap(BUTTONS[i]); }
function btn(name) = [for (b = BUTTONS) if (b[0] == name) b][0];

if (part == "assembly") {
    color(SHELL_COLOR) back_shell();
    color(DOOR_COLOR) door();
    pcb_dummy(); battery_dummy(); speaker_dummy();
    color("gray") speaker_cup();
    caps_colored();
    color([0.53, 0.81, 0.92, 0.25]) front_shell();
} else if (part == "closed") {
    color(SHELL_COLOR) back_shell();
    color(DOOR_COLOR) door();
    color(SHELL_COLOR) front_shell();
    caps_colored();
} else if (part == "back_view") {
    translate([0, 0, CASE_T]) rotate([0, 180, 0]) {
        color(SHELL_COLOR) back_shell();
        color(DOOR_COLOR) door();
        color(SHELL_COLOR) front_shell();
    }
} else if (part == "exploded") {
    translate([0, 0, -22]) color(DOOR_COLOR) door();
    translate([0, 0, -14]) battery_dummy();
    color(SHELL_COLOR) back_shell();
    translate([0, 0, 18]) { pcb_dummy(); speaker_dummy(); color("gray") speaker_cup(); }
    translate([0, 0, 46]) caps_colored();
    translate([0, 0, 66]) color(SHELL_COLOR) front_shell();
} else if (part == "front") {
    if (print_orient) translate([0, 0, CASE_T]) rotate([180, 0, 0]) front_shell(); else front_shell();
} else if (part == "back") {
    back_shell();
} else if (part == "door") {
    door();
} else if (part == "insert_test") {
    insert_test();
} else if (part == "cap_tattle") {
    if (print_orient) cap_print(btn("TATTLE")); else cap(btn("TATTLE"));
} else if (part == "cap_call") {
    if (print_orient) cap_print(btn("CALL")); else cap(btn("CALL"));
} else if (part == "cap_hangup") {
    if (print_orient) cap_print(btn("HANG UP")); else cap(btn("HANG UP"));
} else if (part == "speaker_cup") {
    if (print_orient) translate([0, 0, -(INNER_FRONT - 4 + 3 - 10)]) speaker_cup(); else speaker_cup();
} else if (part == "pcb") {
    pcb_outline_2d();
}
