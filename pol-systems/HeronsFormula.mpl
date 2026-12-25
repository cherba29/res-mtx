
HeronsFormula := proc()
local A, a, b, c, prb,
      s, t, h;
  prb['polynomials']:=[
    a-s-t,
    s^2+h^2-b^2,
    t^2+h^2-c^2,
    2*A-a*h
  ];
  prb['variables'] := ['s','t','h'];
  prb['parameters'] := ['A','a','b','c'];
  prb['nickname'] := "HeronsFormula";
  prb['pname'] := "Herons Formula";
  prb['desc'] := "Herons formula for area of a triangle";
  eval(prb);
end: