
StewartPlatform7x7 := proc()
local prb, qConj, qRotate, qInverse, qProd, r, t, x, P, B, i,
  r_1, r_2, r_3, t_1, t_2, t_3, x_0, x_1, x_2, x_3,
  alpha_1,alpha_2,alpha_3,alpha_4,alpha_5,alpha_6;

  qConj:=proc(A::vector)
    vector([seq([1,-1,-1,-1][i]*A[i],i=1..4)]);
  end:
  qRotate:=proc(R::vector,P::vector)
    qProd(qProd(R,P),qInverse(R));
  end:
  qProd:=proc(A::vector,B::vector)
    local AA,BB,RR;
    AA:=vector([seq(A[i],i=2..4)]);
    BB:=vector([seq(B[i],i=2..4)]);
    RR:=evalm(A[1]*BB+B[1]*AA+linalg[crossprod](AA,BB));
    vector([evalm(A&*qConj(B)),RR[1],RR[2],RR[3]]);
  end:
  qInverse:=proc(A::vector)
    evalm(qConj(A)/linalg[dotprod](A,A));
  end:

  r := vector([1,r_1,r_2,r_3]);
  t := vector([0,t_1,t_2,t_3]);
  x := vector([x_0,x_1,x_2,x_3]);

  P := vector([seq(vector([seq(cat('P',i,j),j=1..4)]),i=1..6)]):
  B := vector([seq(vector([seq(cat('B',i,j),j=1..4)]),i=1..6)]):

  for i from 1 to 6 do
    P[i][1]:=0; 
    B[i][1]:=0; 
  od: 

  prb['polynomials']:=[
    simplify(evalm(linalg[transpose](x)&*qConj(r))),
    simplify(evalm(linalg[transpose](x)&*x)-alpha_1*evalm(linalg[transpose](r)&*r)),
    seq(simplify(evalm(linalg[transpose](P[i])&*qProd(x,r))
       -evalm(linalg[transpose](B[i])&*qProd(r,x))
       -evalm(linalg[transpose](qProd(qProd(r,P[i]),qConj(r)))&*B[i])
       -cat(alpha_,i)*evalm(linalg[transpose](r)&*r)),i=2..6)
  ]:
  prb['parameters']:=[x_0,seq(cat(alpha_,i),i=1..6),
                      seq(seq(B[i][j],j=2..4),i=1..6),
                      seq(seq(P[i][j],j=2..4),i=1..6)];  
  prb['variables'] := [r_1, r_2, r_3, x_1, x_2, x_3];
  prb['nickname'] := "StewartPlatformG7x7";
  prb['pname'] := "Stewart Platform Generic 7x7";
  prb['desc'] := "Stewart Platform Generic 7x7";
  eval(prb);
end: