StewartTheoremProblem := proc()
local Ap, Bp, Cp, Dp, prb, a, c, d, m, n, 
  a_x, a_y, 
  b_x, b_y,
  c_x, c_y,
  d_x, d_y, Distance2;

  a_y:=0:
  c_y:=0:
  b_x:=0:
  d_y:=0:

  Ap:=[a_x,a_y]:
  Bp:=[b_x,b_y]:
  Cp:=[c_x,c_y]:
  Dp:=[d_x,d_y]:

  Distance2:=proc(Ap,Bp)
    (Ap[1]-Bp[1])^2+(Ap[2]-Bp[2])^2;
  end:


  prb['polynomials']:=[
    c^2-Distance2(Ap,Bp),
    a^2-Distance2(Bp,Cp),
    d^2-Distance2(Bp,Dp),
    m^2-Distance2(Ap,Dp),
    n^2-Distance2(Dp,Cp)
  ];

  prb['parameters']:=['c','a','d','m','n'];
  prb['variables']:=convert(indets(prb['polynomials']) minus convert(prb['parameters'],set),list);
  eval(prb);
end: