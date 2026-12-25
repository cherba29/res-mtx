
RoseProblem := proc()
local prb, R,S,C,x,y;
  prb['polynomials'] := [
    R-2*S*C,
    x^2+y^2-R^2,
    y-R*S,
    C^2+S^2-1
  ];
  prb['variables'] := [R, C, S];
  prb['parameters'] := [x,y];
  eval(prb);
end: