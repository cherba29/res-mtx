KSY94exp := proc()
local prb, a,b,c,x,y;
  prb['pname'] := "KSY94exp";
  prb['nickname'] := "KSY94exp";
  prb['desc'] := "Problem used as an example in KSY94 article";
  prb['polynomials'] := [
    a*x^2 + b*x*y + (b+c-a)*x + a*y + 3*(c - 1),
    2*a^2*x^2 + 2*a*b*x*y + a*b*y + b^3,
    4*(a-b)*x + c*(a-b)*y + 4*a*b
  ];

  prb['variables'] := ['x','y'];
  prb['parameters'] := ['a','b','c'];
  eval(prb);
end: