# ---------------------------------------------
# CyclicQuadrilateral
#
# Given four points A,B,C,D in 2D derive condition on the coordinates
# so that all points lie on the circle
#  (x - xo)^2 + (y - yo)^2 = r^2
#
CyclicQuadrilateralPoints := proc()
local prb, xa,xo,ya,yo,r,xb,yb,xc,yc,xd,yd;
  prb['polynomials'] := [
    (xa - xo)^2 + (ya - yo)^2 - r^2,
    (xb - xo)^2 + (yb - yo)^2 - r^2,
    (xc - xo)^2 + (yc - yo)^2 - r^2,
    (xd - xo)^2 + (yd - yo)^2 - r^2
  ];
  prb['variables'] := [xo, yo, r];
  prb['parameters'] := [xa, ya, xb, yb, 
                             xc, yc, xd, yd];
  prb['nickname'] := "CyclicQuadrilateralPoints";
  prb['pname'] := "Condition for Cyclic Quadrilateral based on Points";
  prb['desc'] := "Condition for Cyclic Quadrilateral based on Points";  
  eval(prb);
end proc:

# ---------------------------------------------
# Cyclic Quadrilateral
#
# Given the lengths of diagonals and sides of Quadrilateral 
# determine the condition for it to be cyclic
# so that all points lie on the circle
#  (x - xo)^2 + (y - yo)^2 = r^2
#
CyclicQuadrilateralLengths := proc()
local prb, xa,xo,ya,yo,r,xb,yb,xc,yc,xd,yd, ab,ac,ad,bc,bd,cd;
  prb['polynomials'] := [
    (xa - xb)^2 + (ya - yb)^2 - ab^2,
    (xa - xc)^2 + (ya - yc)^2 - ac^2,
    (xa - xd)^2 + (ya - yd)^2 - ad^2,
    (xb - xc)^2 + (yb - yc)^2 - bc^2, 
    (xb - xd)^2 + (yb - yd)^2 - bd^2,
    (xc - xd)^2 + (yc - yd)^2 - cd^2,
    xa^2 + ya^2 - r^2,
    xb^2 + yb^2 - r^2,
    xc^2 + yc^2 - r^2,
    xd^2 + yd^2 - r^2
  ];
  prb['variables'] := ['r', 'xa', 'ya', 'xb', 'yb', 'xc', 'yc', 'xd', 'yd'];
  prb['parameters'] := ['ab', 'ac', 'ad', 
                             'bc', 'bd', 'cd'];
  prb['nickname'] := "CyclicQuadrilateralLengths";
  prb['pname'] := "Condition for Cyclic Quadrilateral based on Lengths";
  prb['desc'] := "Condition for Cyclic Quadrilateral based on Lengts";  

  eval(prb);
end proc: