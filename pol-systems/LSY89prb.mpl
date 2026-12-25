LSY89problem := proc()
local prb, x, y, c1,c2,c3,c4,c5,u1,u2,u0;
  prb['polynomials'] := [
    x^3*y^2+c1*x^3*y+y^2+c2*x+c3,
    c4*x^4*y^2-x^2*y+y+c5,
    u0 + u1*x + u2*y
  ];
  prb['variables'] := ['x', 'y'];
  prb['parameters'] := [
    'c1','c2','c3','c4','c5','u1','u2','u0'
  ];
  prb['nickname'] := "LSY89";
  prb['pname'] := "LSY89";
  prb['desc'] := " Generic prblem which appeared in LSY89 to demonstrate problem with groebner basis";
  eval(prb);
end: