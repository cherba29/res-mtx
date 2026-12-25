
KissingCirclesProblem := proc()
local tangent, A, B, C, S, prb,
      a_x, a_y, b_x, b_y, c_x, c_y;
  tangent:=proc(A,ra,B,rb)
    (A[1]-B[1])^2+(A[2]-B[2])^2-(ra+rb)^2;
  end:
  A := [a_x,a_y]:
  B := [b_x,b_y]:
  C := [c_x,c_y]:
  S:=[s_x,s_y]:
  prb['polynomials']:=[
    tangent(A,ra,B,rb),
    tangent(A,ra,C,rc),
    tangent(A,ra,S,rs),
    tangent(B,rb,C,rc),
    tangent(B,rb,S,rs),
    tangent(C,rc,S,rs)
  ];
  a_y := 0:
  c_y := 0:
  b_x := 0:
  prb['variables'] := ['a_x','b_y','c_x','s_x','s_y'];
  prb['parameters'] := ['ra','rb','rc','rs'];
  prb['nickname'] := "KissingCirclesProblem";
  prb['pname'] := "Kissing Circles Problem";
  prb['desc'] := "Kissing Circles Problem";  
  eval(prb);
end: