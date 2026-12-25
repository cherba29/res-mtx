PappusTheoremProblem := proc()
local colinear, A, B, C, P, Q, R, S, T, U,
  a_x, a_y, b_x, b_y, c_x, c_y, p_x, p_y, q_x, q_y, 
  r_x, r_y, t_x, u_x, u_y, prb;
  colinear := proc(p,q,r)
    local A;
    A:=matrix([[op(p),1],[op(q),1],[op(r),1]]);
    det(A);
  end:
  A:=[a_x,a_y]: 
  B:=[b_x,b_y]: 
  C:=[c_x,c_y]: 
  P:=[p_x,p_y]:
  Q:=[q_x,q_y]: 
  R:=[r_x,r_y]:
  S:=[0,0]: 
  T:=[t_x,0]: 
  U:=[u_x,u_y]:
  prb['polynomials']:=[
    colinear(A,T,P),
    colinear(S,B,P),
    colinear(A,U,Q),
    colinear(S,C,Q),
    colinear(T,C,R),
    colinear(B,U,R),
    colinear(A,B,C)
  ];
  prb['variables'] := ['a_x','a_y','b_x','b_y','c_x','c_y'];
  prb['parameters'] := convert(indets(prb['polynomials']) minus convert(prb['variables'],set), list);
  eval(prb);
end:
   