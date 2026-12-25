TriangleParallelogramProblem := proc()
local Ap, Bp, Cp, Dp, Ep, Fp, prb, 
    a_x, a_y, b_x, b_y, c_x, c_y, d_x, d_y, e_x, e_y, f_x, f_y, Distance2;

  Distance2:=proc(Ap,Bp)
    (Ap[1]-Bp[1])^2+(Ap[2]-Bp[2])^2;
  end:

  e_y := 0:
  c_y := 0:
  d_x := 0:

  Ap := [a_x, a_y]:
  Bp := [b_x, b_y]:
  Cp := [c_x, c_y]:
  Dp := [d_x, d_y]:
  Ep := [e_x, e_y]:
  Fp := [f_x, f_y]:

  prb['polynomials']:=[
    expand(Distance2(Ap,Fp)-Distance2(Fp,Dp)),
    expand(Distance2(Ap,Fp)-Distance2(Ap,Dp)),
    expand(Distance2(Ap,Bp)-Distance2(Bp,Ep)),
    expand(Distance2(Ap,Bp)-Distance2(Ap,Ep)),
    expand(Distance2(Ap,Dp)-Distance2(Bp,Cp)),
    expand(Distance2(Ap,Bp)-Distance2(Dp,Cp))
  ];
  prb['parameters']:=['e_x','f_x','f_y','c_x'];
  prb['variables']:=convert(indets(prb['polynomials']) minus convert(prb['parameters'],set),list);
  eval(prb);
end: