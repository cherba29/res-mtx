Dialytic:=module()
option `Copyright (C) Arthur D. Chtcherba Dec 2003`;
description "Set of procedures to construct Dialytic Matrices";

export  SizeDialyticMatrix, 
	ConstructDialyticMatrix;

#-------------------------------------------------------------------------------------------
# Given a set of monomials of cardinality (d+1) and list of (d+1) polynomials construct
# a matrix where each polynomial is translated by its own set of vectors (monomials)
# i'th polynomial is named f(i-1), hence one gets f0,...,fd (d -dimension, number of variables)
# Returns:
# Matrix
# bt - row names
# xt - column names
# order - defines monomial order
# groupby - is either `polynomial` or `multiplier`
ConstructDialyticMatrix :=proc(B::list, pols::list(polynom), vars::list(name), bt::name, xt::name)
local nRows,  
      tb, 
      cf, p,
      colH,    # Column Header
      rowH,    # Row header
      nPols,
      i,j,k,
      t,
      mon,
      nTerms,
      M, groupby, order, mult;

  if (nops(B) <> nops(pols)) then
     ERROR("Number of multplier sets does not match number of polynomials");
  fi;

  groupby := `polynomial`;
  order := plex;
  if (nargs > 5) then
    order := args[6];
    if (nargs > 6) then
      groupby := args[7];
    fi;
  fi;

  tb := table();
  colH := {};
  nPols := nops(pols);
  nRows := 0;
  rowH := [];
  if (groupby = `multiplier`) then
    mult := {};
    for i from 1 to nPols do
      mult := mult union {op(B[i])};
    od;
    if (nops(mult) > 1) then
        mult := convert(sort(convert(mult, `+`), vars, plex), list);
    fi;
    for i from 1 to nops(mult) do
      mon := mult[i];
      for j from 1 to nPols do
        if (member(mon, B[j])) then
          nRows := nRows + 1;
          rowH := [op(rowH), mon*cat(`f`,j-1)];
          p := expand(mon*pols[j]);
          cf := [coeffs(p, vars, 't')];
          colH := colH union {t};
          t := [t];
          for k from 1 to nops(t) do
            tb[nRows,t[k]] := cf[k];
          od;
        fi;
      od;

    od;

  else
    for i from 1 to nPols do
      for j from 1 to nops(B[i]) do 
        mon := B[i][j];
        nRows := nRows + 1;
        rowH := [op(rowH), mon*cat(`f`,i-1)];
        p := expand(mon*pols[i]);
        cf := [coeffs(p, vars, 't')];
        colH := colH union {t};
        t := [t];
        for k from 1 to nops(t) do
          tb[nRows,t[k]] := cf[k];
        od;
      od;
    od;
  fi;

  # Sort column header in ascending total degree order
  nTerms := nops(colH);

  if (nTerms > 1) then
    colH := convert(sort(convert(colH, `+`), vars, order), list);
  else
    colH := convert(colH, list);
  fi;

  M := Matrix(nRows, nTerms);
  for i from 1 to nRows do
   for j from 1 to nTerms do
     if (assigned(tb[i, colH[j]])) then
       M[i,j] := tb[i, colH[j]];
     else
       M[i,j] := 0;
     fi;
   od;
  od;
  xt := colH;
  bt := rowH;
  M;
end:
#**********************************************************************************************
#-------------------------------------------------------------------------------------------
# Given a list of list of monomials of cardinality (d+1) and list of (d+1) polynomials compute
# the size of a dialytic matrix where each polynomial is "translated" by its set of monomials.
# i'th polynomial is named f(i-1), hence one gets f0,...,fd (d -dimension, number of variables)
# Returns:
# tuple [#rows, #cols]
SizeDialyticMatrix :=proc(B::list, pols::list(polynom), vars::list(name), bt::name, xt::name)
local nRows,  
      tb, 
      cf, p,
      colH,    # Column Header
      rowH,    # Row header
      nPols,
      i,j,k,
      t,
      mon,
      nTerms,
      M, groupby, order, mult;

  groupby := `polynomial`;
  order := plex;
  if (nargs > 5) then
    order := args[6];
    if (nargs > 6) then
      groupby := args[7];
    fi;
  fi;

  tb := table();
  colH := {};
  nPols := nops(pols);
  nRows := 0;
  rowH := [];
  if (groupby = `multiplier`) then
    mult := {};
    for i from 1 to nPols do
      mult := mult union {op(B[i])};
    od;
    mult := convert(sort(convert(mult, `+`), vars, plex), list);
    for i from 1 to nops(mult) do
      mon := mult[i];
      for j from 1 to nPols do
        if (member(mon, B[j])) then
          nRows := nRows + 1;
          rowH := [op(rowH), mon*(`f`.(j-1))];
          p := expand(mon*pols[j]);
          cf := [coeffs(p, vars, 't')];
          colH := colH union {t};
        fi;
      od;

    od;

  else
    for i from 1 to nPols do
      for j from 1 to nops(B[i]) do 
        mon := B[i][j];
        nRows := nRows + 1;
        rowH := [op(rowH), mon*(`f`.(i-1))];
        p := expand(mon*pols[i]);
        cf := [coeffs(p, vars, 't')];
        colH := colH union {t};
      od;
    od;
  fi;

  # Sort column header in ascending total degree order
  nTerms := nops(colH);

  if (nTerms > 1) then
    colH := convert(sort(convert(colH, `+`), vars, order), list);
  else
    colH := convert(colH, list);
  fi;

  xt := colH;
  bt := rowH;
  [nops(rowH),nops(colH)];
end:
end module: