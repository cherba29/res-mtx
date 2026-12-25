SmallHexagonG := proc()
local prb, x,y, a1, a2, a3, a4, a5, a6, a7, b1, b2, b3, b4, b5, b6, b7, c1, c2, c3, c4, c5, c6, c7;

prb['variables'] := ['x', 'y'];
prb['nickname'] := "SmallHexagonG";
prb['pname'] := "generic small hexagon";
prb['parameters'] := ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7',
                     'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7',
                     'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7'];
prb['desc'] := "Unmixed generic small hexagon";
prb['polynomials'] := [
  a1+a2*y+a3*x+a4*x*y+a5*x*y^2+a6*x^2*y+a7*x^2*y^2, 
  b1+b2*y+b3*x+b4*x*y+b5*x*y^2+b6*x^2*y+b7*x^2*y^2,
  c1+c2*y+c3*x+c4*x*y+c5*x*y^2+c6*x^2*y+c7*x^2*y^2];
  eval(prb);
end:  