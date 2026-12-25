Menger:=proc(n)
  local i, j, m;
  m:=matrix(n+2,n+2);
  for i from 1 to n+2 do
    for j from 1 to n+2 do
      if (i=j) then m[i,j]:=0;
      else if (i=1 or j=1) then m[i,j]:=1;
      else if (i<j) then m[i,j]:=cat(`s`,i-1,j-1);
      else m[i,j]:=cat(`s`,j-1,i-1);
      fi; fi; fi;
    od;
  od;
  eval(m):
end:
#=============================================================
TetrahedronUniqueProblem:=proc(n::integer)
local prb;


  Area2:=proc(var::name,dim::integer)
    (-1)^(dim+1)*2^(dim)*(dim!)^2*var^2-det(Menger(dim));
  end:

  Area2ofTriangle:=proc(a,b,c)
    local s;
    s:=(a+b+c)/2;
    s*(s-a)*(s-b)*(s-c);
  end:

  Area2ofTriangle2:=proc(A::name,a2,b2,c3)
    local s12, a13, s23;
    expand(16*A+det(subs(s12=a2,s13=b2,s23=c2,Menger(2))));
  end:

  prb['polynomials'] := [
    Area2(V,3),
    Area2ofTriangle2(A4,s12,s13,s23),
    Area2ofTriangle2(A3,s12,s14,s24),
    Area2ofTriangle2(A2,s13,s14,s34),
    Area2ofTriangle2(A1,s23,s24,s34),
    16*(6*'V'*'R')^2-expand(16*Area2ofTriangle(s12*s34,s13*s24,s14*s23))];
  prb['variables'] := [s12,s13,s14,s23,s24,s34]; 
  prb['parameters'] := [A1,A2,A3,A4,V,R,prb['variables'][n]];
  prb['variables'] := subsop(n=NULL,prb['variables']);

  eval(prb);
end proc:

#=============================================================

TetrahedronUnique2Problem:=proc(n::integer)
local prb;
  prb['polynomials'] := [
  288*V^2+2*s23*s24*s34+2*s12*s34^2+2*s13*s24^2+2*s14*s23^2+2*s13^2*s24+2*s14^2*s23
         +2*s12^2*s34+2*s13*s14*s34-2*s13*s24*s34-2*s13*s12*s34-2*s14*s12*s23-2*s12*s13*s24
         +2*s12*s24*s14-2*s14*s23*s13-2*s14*s12*s34-2*s13*s24*s14-2*s13*s24*s23-2*s12*s24*s34
         +2*s12*s23*s13-2*s14*s23*s34-2*s12*s23*s34-2*s14*s24*s23, 
    16*A4+s23^2-2*s12*s23-2*s23*s13+s13^2-2*s13*s12+s12^2, 
    16*A3+s23^2-2*s12*s23-2*s14*s23+s14^2-2*s14*s12+s12^2, 
    16*A2+s23^2-2*s12*s23-2*s14*s23+s14^2-2*s14*s12+s12^2, 
    16*A1+s23^2-2*s12*s23-2*s24*s23+s24^2-2*s12*s24+s12^2, 
    576*V^2*R^2-2*s12^2*s34^2*s13^2*s24^2-2*s12^2*s34^2*s14^2*s23^2
         -2*s13^2*s24^2*s14^2*s23^2+s14^4*s23^4+s13^4*s24^4+s12^4*s34^4];
  prb['variables'] := [s12,s13,s14,s23,s24,s34]; 
  prb['parameters'] := [A1,A2,A3,A4,V,R,prb['variables'][n]];
  prb['variables'] := subsop(n=NULL,prb['variables']);

  eval(prb);
end proc:
#=============================================================

TetrahedronUnique3Problem:=proc(n::integer)
local prb;
  prb['polynomials'] := [
    288*TVol^2+2*s23*s24*s34+2*s12*s34^2+2*s13*s24^2+2*s14*s23^2+2*s13^2*s24+2*s14^2*s23
         +2*s12^2*s34+2*s13*s14*s34-2*s13*s24*s34-2*s13*s12*s34-2*s14*s12*s23-2*s12*s13*s24
         +2*s12*s24*s14-2*s14*s23*s13-2*s14*s12*s34-2*s13*s24*s14-2*s13*s24*s23-2*s12*s24*s34
         +2*s12*s23*s13-2*s14*s23*s34-2*s12*s23*s34-2*s14*s24*s23, 
    16*A4+s23^2-2*s12*s23-2*s23*s13+s13^2-2*s13*s12+s12^2, 
    16*A3+s23^2-2*s12*s23-2*s14*s23+s14^2-2*s14*s12+s12^2, 
    16*A2+s23^2-2*s12*s23-2*s14*s23+s14^2-2*s14*s12+s12^2, 
    16*A1+s23^2-2*s12*s23-2*s24*s23+s24^2-2*s12*s24+s12^2, 
    16*(6*TRad*TVol)^2+(s12*s34+s13*s24-s14*s23)*(s13*s24+s14*s23-s12*s34)*(s13*s24+s14*s23+s12*s34)*(-s13*s24+s14*s23+s12*s34)
  ];
  prb['variables'] := [s12,s13,s14,s23,s24,s34]; 
  prb['parameters'] := [A1,A2,A3,A4,TVol,TRad,prb['variables'][n]];
  prb['variables'] := subsop(n=NULL,prb['variables']);

  eval(prb);
end proc:
