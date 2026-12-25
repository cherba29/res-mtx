#------------------------------------------------------------
SumOfSquares := proc(N::posint)
  local p, i, pol;
  p['polynomials'] := [];
  p['variables'] := [];
  p['parameters'] := ['y'];
  p['pname'] := cat("Sum Squares n=", N);
  p['desc'] := cat("Sum of Squares, n=", N);
  p['nickname'] := cat("SumSquares", N);

  pol := 'y';

  for i from 1 to N do
    p['polynomials'] := [op(p[polynomials]), cat(`x`,i)^2-cat(`s`,i)];
    p['parameters'] := [op(p[parameters]), cat(`s`,i)];
    p['variables'] := [op(p[variables]), cat(`x`,i)];
    pol := pol - cat(`x`,i);
  od;
  p['polynomials'] := [op(p['polynomials']), pol];
  eval(p);
end:
#------------------------------------------------------------
KnapsackProblem := proc(N::posint)
  local p, i, pol;
  p['polynomials'] := [];
  p['variables'] := [];
  p['parameters'] := ['S'];
  p['pname'] := cat("Knapsack Problem n=", N);
  p['desc'] := cat("Knapsack Problem, n=", N);
  p['nickname'] := cat("Knapsack", N);

  pol := 'S';

  for i from 1 to N do
    p['polynomials'] := [op(p['polynomials']), cat(`x`,i)*(cat(`x`,i)-cat(`s`,i))];
    p['parameters'] := [op(p['parameters']), cat(`s`,i)];
    p['variables'] := [op(p['variables']), cat(`x`,i)];
    pol := pol - cat(`x`,i);
  od;
  p['polynomials'] := [op(p['polynomials']), pol];
  eval(p);
end:

#-----------------------------------------------------------
# Given a positive integer, construct a problem definition
# For cyclic roots

CyclicRoots := proc(N::posint)
  local p, i, j, k, t, varset, m, pol;

  p['variables'] := [];
  for i from 1 to N-1 do
    p['variables'] := [op(p['variables']), cat(`x`,i)];
  od:
  p['parameters'] := [cat(`x`,N)];

  varset := [ op(p['variables']), op(p['parameters'])];

  p['pname'] := cat("CyclicRoots n = ",N);
  p['nickname'] := cat("CyclicRoots",N);
  p['desc'] := cat("CyclicRoots Problem, n = ", N);
  p['polynomials'] := [];

  for i from 0 to N-2 do
    pol := 0;
    for j from 0 to N-1 do
      t:=1;
      for k from 0 to i do
        t:=t*cat(`x`,(((j+k)mod N)+1));
      od;
      pol:=pol+t;
    od;
    p['polynomials'] := [op(p['polynomials']), pol];
  od;
  m := convert(varset, `*`);
  p['polynomials'] := [op(p['polynomials']), m-1];
  eval(p);
end:
#-----------------------------------------------------------
# Given a positive integer, construct a problem definition
# For cyclic roots
# This is alternative definition where yi = xi / xn
# which makes it a little smaller problem

CyclicRootsAlternative := proc(N::posint)
  local p, i,varset, m, pol, ch, j, t;

  p['variables'] := [];
  for i from 1 to N-2 do
    p['variables'] := [op(p['variables']), cat(`y`,i)];
  od:
  p['parameters'] := [cat(y,i)];
  varset := [ op(p['variables']), op(p['parameters']), 1];

  p['pname'] := cat("CyclicRoots Problem Alternative, n = ", N);
  p['desc'] := cat("CyclicRoots Problem Alternative, n = ", N);
  p['nickname'] := cat("CyclicRootAlt", N);
  p['polynomials'] := [];

  for i from 1 to N-1 do
    ch := combinat:-choose(N,i);
    pol := 0;
    for t in ch do
      m := 1;
      for j from 1 to i do
        m := m*varset[t[j]];
      od;
      pol := pol + m;
    od;
    p['polynomials'] := [op(p['polynomials']), pol];
  od;
  eval(p);
end:

