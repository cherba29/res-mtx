# Dixon/Bezout Resultant Package
# Date: Sep, 2003 Version 1.5
# Author: Arthur D. Chtcherba
# Email: cherba@cs.panam.edu

# Implements:  (See accompaning manual for details)
#  Dixon/Multivariate Bezoutian method to compute
#  the resultant of a polynomial system, introduced by Kapur/Saxena and Yang 1994
#
#  Dixon Dialytic method of A.D. Chtcherba and D. Kapur
#---------------------------------------------------------------------------------------------------------
#  Exported Methods:
#    mtx := DixonMatrix(pols, vars, order, 'rowH', 'colH', [roworder], [colorder])
#     input:  
#        pols - (d+1) polynomials
#        vars - d variables
#        order - specify order function of monomials which determines order arrangement of rows and columns
#                Note: maple has build in orders like: plex, tdeg, ...
#        rowH - name to assign
#        colH - name to assign
#        roworder - optional, specifies monomial order, to arrange matrix rows, 
#                   possible orders include plex, tdeg, ...
#        colorder - optional, specifies monomial order, to arrange matrix columns
#                   possible orders include plex, tdeg, ...
#     returns
#         mtx  - polynomial matrix
#         rowH - "row header", monomials (in terms of new variables "vars[i]_") labeling rows of the matrix
#         colH - "column header", monomials (in terms of vars[i]) labeling rows of the matrix
#     Implementation:
#       Calls function "DixonPolynomial", and then arranges terms in a polynomial matrix.
#----------------------------------------------------------------------------------------------------------
#  dixPol := DixonPolynomial(pols, vars, [newVars])
#     input:
#        pols - list of (d+1) polynomials (different order just changes sign)
#        vars - list d variables (different order produce completely different polynomials !)
#        newVars - a name for output or a list of new variables
#     output:
#        dixPol - expanded Dixon polynomial
#        newVars - a list of new variables if was given as name in input, otherwise unchanged
#     Implementation:
#        Expands cancelation matrix, by brute force, i.e. using maple LinearAlgebra, det function.
#        Slow for very big with many variables polynomials.
#     Example:
#       dixPol := DixonPolynomial(myPolSystem, [x,y]);
#      or
#       dixPol := DixonPolynomial(myPolSystem, [x,y],[alpha,beta]);
#      or
#      > dixPol := DixonPolynomial(myPolSystem, [x,y], newVar):
#      > newVars;
#                       [x_, y_]
#----------------------------------------------------------------------------------------------------------
#  mtx := CancelationMatrix(pols, vars, [newVars])
#      same as dixPol which is determinant of Cancelation matrix, except determinant is not computed
#----------------------------------------------------------------------------------------------------------
#  mults:=DixonMults(g:polynom, pols::list(polynom), vars::list(symbol) T::name, rowH::name, colH::name, [order], [groupby])
#    Description:
#        Based on formula "g Theta = T x M", where Theta is Dixon matrix, T is some transformation matrix
#        and M is Sylvester-type matrix, compute T, and multipliers used for constructing M.
#    Inputs: 
#        g - arbitrary polynomial, often single monomial
#        pols - system of d+1 polynomials
#        vars - d - variables in the system
#        T - name to assign
#        rowH - name to assign
#        colH -  name to assign
#        order - optional, can be any monomial order default plex.
#                  Specifies how to arrange rows of matrix T.
#        groupby - optional, possible values `polynomial` or `multiplier`. Default `multiplier`.
#                  Specifies how to arrange columns of matrix T.
#    Outputs:
#        mults - a list of list of monomial multipliers for each of the polynomials to construct Sylvester-type matrix.
#        T -  transformation matrix.
#        rowH - (list of manomials) row header for the transformation matrix.
#        colH - (list of pol names) column header for the transformation matrix.
#
##################################################################################
Dixon := module()

export DixonPolynomial, 
       DixonMatrix, 
       DixonDialytic,
       DixonMults,
       DixonSupport,
       CancelationDivMatrix,
       CancelationMatrix,
       LambdaMatrix,
# Auxilary useful functions
       Polynomial2Matrix,  # Translate polynomial into matrix, by decomposing it based on two sets of variables.
       RSCCriteria, RSC,
       RandomSpecialize; 

#*********************************************************************************
DixonMatrix := proc(pols::list(polynom), vars::list(name), rowH::symbol, colH::symbol)
local dixPol, newVars, roworder, colorder;
  if (nargs > 4) then
    roworder := args[5];
    if (nargs > 5) then
      colorder := args[6];
    else
      colorder := tdeg;
    fi;
  else
    roworder := tdeg;
    colorder := tdeg;
  fi;
  dixPol := DixonPolynomial(pols, vars, 'newVars');
  Polynomial2Matrix(dixPol, newVars, vars, rowH, colH, roworder, colorder);
end proc:
#*********************************************************************************
CancelationDivMatrix := proc(pols::list(polynom), vars::list(symbol))
local new_vars, nVars, nPols, CM, i, j, dv, dixp;

  # Do parameter checking
  if (nargs > 3) then
     ERROR("Too many arguments");
  else 
    if (nargs < 2) then
      ERROR("Too few arguments");
    fi;
  fi;
 
  nPols := nops(pols);
  nVars := nops(vars);

  if not(nPols = nVars + 1) then
     ERROR(`Number of equations should be number of variables plus one, but number of equations is %1 and number of vairables is %2`, nPols, nVars);
  fi;
  
  if (nargs = 3) then
    if type(args[3],symbol) then
      new_vars := [seq(cat(vars[i],`_`),i=1..nVars)];
      assign(args[3], new_vars);
    else
      if type(args[3],list(symbol)) then
        new_vars := args[3];
      else
        ERROR("Optional argument is expected to be of type symbol or list of symbols")
      fi;
    fi;
  fi;

  # Construct Cancelation Matrix
  CM := Matrix(nPols,nPols);

  for i from 1 to nPols do
    for j from 1 to nPols do
      if (i = 1) then
        CM[i,j] := pols[j];
      else
        CM[i,j] := subs(vars[i-1]=new_vars[i-1], CM[i-1,j]);
      fi;
    od;
  od;

  # Now, divide the determinant by the product of (vars[i-1] - new_vars[i-1]).
  # This is accomplished by subtracting ith row from the (i+1)^th, and
  # dividing the result by (vars[i-1] - new_vars[i-1]).

  for i from nPols by -1 to 2 do
    dv := (vars[i-1] - new_vars[i-1]);
    for j from 1 to nPols do
      CM[i, j] := simplify((CM[i, j] - CM[i-1, j])/dv);
    od;
  od;
  CM;
end proc:  
#*********************************************************************************
CancelationMatrix := proc(pols::list(polynom), vars::list(symbol))
local new_vars, nVars, nPols, CM, i, j, dv, dixp;

  # Do parameter checking
  if (nargs > 3) then
     ERROR("Too many arguments");
  else 
    if (nargs < 2) then
      ERROR("Too few arguments");
    fi;
  fi;
 
  nPols := nops(pols);
  nVars := nops(vars);

  if not(nPols = nVars + 1) then
     ERROR(`Number of equations should be number of variables plus one, but number of equations is %1 and number of vairables is %2`, nPols, nVars);
  fi;
  
  if (nargs = 3) then
    if type(args[3],symbol) then
      new_vars := [seq(cat(vars[i],`_`),i=1..nVars)];
      assign(args[3], new_vars);
    else
      if type(args[3],list(symbol)) then
        new_vars := args[3];
      else
        ERROR("Optional argument is expected to be of type symbol or list of symbols")
      fi;
    fi;
  fi;

  # Construct Cancelation Matrix
  CM := Matrix(nPols,nPols);

  for i from 1 to nPols do
    for j from 1 to nPols do
      if (i = 1) then
        CM[i,j] := pols[j];
      else
        CM[i,j] := subs(vars[i-1]=new_vars[i-1], CM[i-1,j]);
      fi;
    od;
  od;

  # Now, divide the determinant by the product of (vars[i-1] - new_vars[i-1]).
  # This is accomplished by subtracting ith row from the (i+1)^th, and
  # dividing the result by (vars[i-1] - new_vars[i-1]).

  #for i from nPols by -1 to 2 do
  #  dv := (vars[i-1] - new_vars[i-1]);
  #  for j from 1 to nPols do
  #    CM[i, j] := simplify((CM[i, j] - CM[i-1, j])/dv);
  #  od;
  #od;
  CM;
end proc:  

#*********************************************************************************
DixonPolynomial := proc(pols::list(polynom), vars::list(symbol))
local new_vars, nVars, nPols, CM, i, j, dv, dixp;

  # Do parameter checking
  if (nargs > 3) then
     ERROR("Too many arguments");
  else 
    if (nargs < 2) then
      ERROR("Too few arguments");
    fi;
  fi;
 
  nPols := nops(pols);
  nVars := nops(vars);

  if not(nPols = nVars + 1) then
     ERROR(`Number of equations should be number of variables plus one, but number of equations is %1 and number of vairables is %2`, nPols, nVars);
  fi;
  
  if (nargs = 3) then
    if type(args[3],symbol) then
      new_vars := [seq(cat(vars[i],`_`),i=1..nVars)];
      assign(args[3], new_vars);
    else
      if type(args[3],list(symbol)) then
        new_vars := args[3];
      else
        ERROR("Optional argument is expected to be of type symbol or list of symbols")
      fi;
    fi;
  fi;

  # Construct Cancelation Matrix
  CM := Matrix(nPols,nPols);

  for i from 1 to nPols do
    for j from 1 to nPols do
      if (i = 1) then
        CM[i,j] := pols[j];
      else
        CM[i,j] := subs(vars[i-1]=new_vars[i-1], CM[i-1,j]);
      fi;
    od;
  od;

  # Now, divide the determinant by the product of (vars[i-1] - new_vars[i-1]).
  # This is accomplished by subtracting ith row from the (i+1)^th, and
  # dividing the result by (vars[i-1] - new_vars[i-1]).

  for i from nPols by -1 to 2 do
    dv := (vars[i-1] - new_vars[i-1]);
    for j from 1 to nPols do
      CM[i, j] := simplify((CM[i, j] - CM[i-1, j])/dv);
    od;
  od;
  dixp := expand(eval(LinearAlgebra:-Determinant(CM, method=fracfree))):  # Dixon Polynomial
end proc:  
#**********************************************************************************************  
Polynomial2Matrix := proc(pol::polynom, rowVars::list(name), colVars::list(name), rowH::name, colH::name, roworder, colorder)
local rowPols, nRows, rowMon, rowMonS, row, col, colMon, nCols, M, i,j,polCoeffs,polColMon;
  rowPols := [coeffs(pol, rowVars, 'rowMon')];
  nRows := nops(rowPols);
  rowMon := [rowMon];

  coeffs(pol, colVars,'colMon');
  colMon := [colMon];
  nCols := nops(colMon);

  if (nCols > 1) then
    colMon := convert(sort(convert(colMon,`+`),colVars, colorder),list);
  fi;
  if (nRows > 1) then
    rowMonS := convert(sort(convert(rowMon,`+`), rowVars, roworder),list);
  else
    rowMonS := rowMon;
  fi;

  M := Matrix(nRows, nCols);
  for i from 1 to nRows do
    member(rowMonS[i], rowMon, 'row');
    polCoeffs := [coeffs(rowPols[row], colVars,'polColMon')];
    polColMon := [polColMon];

    for j from 1 to nops(polColMon) do 
       member(polColMon[j], colMon, 'col');
       M[row,col]:=polCoeffs[j];
    od:
  od:

  rowH := rowMon;
  colH := colMon;
  M;
end:
#**********************************************************************************************
DixonMults := proc(g::polynom, pols::list(polynom), vars::list(symbol), T::symbol, rowH::symbol, colH::symbol)
local groupby, order, nPols, mon, mult, rowNames, TMtable, nCols, 
  i, p, tm, j, k, TM, rc, colNames, cheaderNames, m, newPols;


  groupby := `polynomial`;  # Group matrix columns by polynomial, not by multiplier
  order := plex;            # Order matrix row by monomials using lex order
  
  # See if optional arguments for groupby and order have been specified  
  if (nargs > 5) then
    order := args[6];
    if (nargs > 6) then
      groupby := args[7];
    fi;
  fi;

  nPols := nops(pols);  # Number of polynomials in the system
  
  mult := [seq([], i=1..nPols)];  # Dialytic multiplies
  rowNames := {};                 # Row names/labels for matrix T
  TMtable := table();             # Table used to construct matrix T

  nCols := 0;     # Count number of columns
  
  for i from 1 to nPols do 
     newPols := subsop(i=g, pols);   # Substitute ith polynomial by g
     tm := DixonMatrix(newPols, vars, 'rowHi', 'colHi');  # Construct corresponding Dixon matrix
     # Add matrix to the table for for future construction of matrix T
     for j from 1 to nops(rowHi) do
       for k from 1 to nops(colHi) do
          if (tm[j,k]<>0) then 
             TMtable[i,rowHi[j],k] := tm[j,k];
          fi;
       od;
     od;
     mult[i] := colHi;              # Dixon matrix column labels are multipliers
     nCols := nCols + nops(colHi);  # Count number of new columns
     rowNames := rowNames union convert(rowHi,set); # Keep track of all rows
  od;
  #------------------------------------------------
  # Reconstruct matrix T from the table
  rowNames := convert(rowNames, list);
  TM := Matrix(nops(rowNames),nCols,0);
  rc := 0;
  cheaderNames := [];

  if (groupby = `multiplier`) then
     colNames := {}; 
     # Compute Union of All multiplies
     for i from 1 to nPols do 
       colNames := colNames union convert(mult[i],set); 
     od;
     # Sort them
     if (nops(colNames)>1) then 
       colNames := convert(sort(convert(colNames, `+`), vars, order), list); 
     else 
       colNames := convert(colNames, list); 
     fi;
     # Fill in the matrix
     for m in colNames do
       for i from 1 to nPols do
         if (member(m, mult[i], 'pos')) then
           rc := rc+1;
           cheaderNames := [op(cheaderNames), m*cat(`f`,(i-1))];
           for k from 1 to nops(rowNames) do
             if (assigned(TMtable[i, rowNames[k], pos])) then
               TM[k,rc] := TMtable[i, rowNames[k], pos];
             fi;
           od;
         fi;
       od;
     od;
   else
     # Fill in the matrix polynomial by polynomial
     rc:=1;
     for i from 1 to nPols do
        for j from 1 to nops(mult[i]) do
           cheaderNames := [op(cheaderNames), (mult[i][j])*cat(`f`,(i-1))];
           for k from 1 to nops(rowNames) do
             # print("Pol: ",i,"Row: ", rowNames[k],"Mult: ",j);
             if (assigned(TMtable[i, rowNames[k], j])) then
               TM[k, rc] := TMtable[i, rowNames[k], j];
             fi;
          od;
          rc := rc + 1;
       od;        
     od;
  fi;
  # Return Computed Values
  rowH := rowNames;
  colH := cheaderNames;
  T := TM;
  mult;
end:
#===========================================================================
RSCCriteria := proc(M::Matrix, varLst::list(name))
  local rows, cols, i, j, rM, rN, N, Ms, lst, iCols, p, v, substLst;

  (rows, cols) := Dimension(M);

  # Collect the names of all variables apearing in the matrix

  #printf(`Matrix is %d x %d\n`, rows, cols);

  #varLst := {};
  #for i from 1 to rows do
  #  for j from 1 to cols do
  #    varLst := varLst union indets(M[i,j]);
  #  od;
  #od;

  # Create Substitution List
  substLst := []:
  p := 137;
  for v in varLst do 
    p := nextprime(p);
    substLst := [op(substLst),v=p]: 
  od:

  # Create Numberic Matrix
  Ms := Matrix(rows,cols);
  for i from 1 to rows do
    for j from 1 to cols do
      Ms[i,j] := subs(op(substLst),M[i,j]);
    od:
  od:

  rM := Rank(Ms);
  lst := [seq(i, i=1..cols)];
  printf("The matrix has rank %d\n", rM);
  iCols := [];
  for i from 1 to cols do
     N := SubMatrix(Ms, 1..rows, subsop(i=NULL, lst));
     rN := Rank(N);
     printf("M\\C_%d rank is %d\n", i, rN);
     if (rN < rM) then
       iCols := [op(iCols), i];
     fi;
  od;
  if (nops(iCols) = 0) then
    printf("Failed\n");
  else
    printf("# of indep cols %d out of %d\n", nops(iCols), cols);
  fi;
  iCols;
end:
#====================================================================
# RankSubMinorConstruction

RSC := proc(M::Matrix, varLst::list(name))
  local rows, cols, i, j, rM, rN, N, Um, Ms, lst, iCols, p, v, substLst, newLst;

  (rows, cols) := LinearAlgebra:-Dimension(M);

  # Collect the names of all variables apearing in the matrix

  #printf(`Matrix is %d x %d\n`, rows, cols);

  #varLst := {};
  #for i from 1 to rows do
  #  for j from 1 to cols do
  #    varLst := varLst union indets(M[i,j]);
  #  od;
  #od;

  # Create Substitution List
  substLst := []:
  p := 137;
  for v in varLst do 
    p := nextprime(p);
    substLst := [op(substLst),v=p]: 
  od:

  # Create Numberic Matrix
  Ms := Matrix(rows,cols);
  for i from 1 to rows do
    for j from 1 to cols do
      Ms[i,j] := subs(op(substLst),M[i,j]);
    od:
  od:

  Um := LinearAlgebra:-LUDecomposition(Ms, output='U');

  lst := array(1..cols,[seq([], i=1..cols)]);
  # printf("The matrix has rank %d\n", rM);
  for i from 1 to cols do
    for j from min(i,rows) to 1 by -1 do
      if (Um[j,i] <> 0) then
        lst[j] := [op(lst[j]), i];
        break;
      fi;
    od;
  od;
  newLst := [];
  for i from 1 to cols do
    if (nops(lst[i])>0) then newLst := [op(newLst), lst[i]]; fi;
  od;
  newLst;
end:
#==================================================================
RandomSpecialize := proc(A, vars::list(name), rng::range) 
local gen, v, substLst;
  gen := rand(rng);
  # Create Substitution List
  substLst := []:
  for v in vars do 
    substLst := [op(substLst),v=gen()]: 
  od:
  subs(op(substLst), eval(A));
end proc:

LambdaMatrix:=proc(pols::list, vars::list, rowH::name, colH::name,minors::name, minorvals::name)
local nPols, nVars, newVars, F, chs, dts, drowH, dcolH, i, j, k, l, sM, dt, mons, monMatrix,
t, t_, terms, terms_, degrees, monDt, monProd, tb, DM, nRows, nCols, monsRows, div,
cfs, cfss,chvars;

  nPols := nops(pols);
  nVars := nops(vars);
  newVars := [seq(cat(vars[i],`_`),i=1..nVars)];
  div := product(vars[i]-newVars[i],i=1..nVars);

  # Convert Polynomial system to matrix form
  F:=Dialytic:-ConstructDialyticMatrix([seq([1],i=1..nPols)], pols,vars,'frowH','fcolH');
  chs:=combinat[choose](nops(fcolH),nPols);

  dts:=[];
  tb := table();
  drowH := {};
  dcolH := {};

  for i from 1 to nops(chs) do
    sM := LinearAlgebra:-SubMatrix(F,1..nPols,chs[i]);
    dt := factor(LinearAlgebra:-Determinant(sM));

    mons := [seq(fcolH[chs[i][j]],j=1..nPols)]; # Get monomials for this submatrix

    # If not all variables are present then monomial det is zero
    chvars := indets(mons);
    if (nops(chvars) = nops(frowH)-1) then 
      # Construct Monomial matrix
      monsRows := [mons];
      for k from 2 to nPols do
         monsRows := [op(monsRows),subs(vars[k-1]=newVars[k-1],monsRows[-1])];
      od;

      monMatrix := Matrix(monsRows);
      monDt := simplify(expand(simplify(LinearAlgebra:-Determinant(monMatrix)/div)));
      if (monDt <> 0) then 

         monProd := product(mons[j],j=1..nPols);
         degrees := [seq(degree(monProd, vars[j]),j=1..nVars)];
         dts:=[op(dts),dt]; 

         # Enter the terms of into table which later will be converted into Dixon matrix
         cfs:=[coeffs(monDt, vars, 'terms')];     
         terms := [terms];
         for k from 1 to nops(terms) do
           t := terms[k];
           cfss := [coeffs(cfs[k], newVars, 'terms_')];
           terms_ := [terms_];
           for l from 1 to  nops(terms_) do
             t_ := terms_[l];
             if (assigned(tb[t_,t])) then
               tb[t_,t]:=tb[t_,t]+cfss[l]*cat('_lambda',i);
             else
               tb[t_,t]:=cfss[l]*cat('_lambda',i);
             fi;
             drowH := drowH union {t_};
           od;
           dcolH := dcolH union {t};
         od;
      else 
         dts:=[op(dts),0];
      fi;
    else
      dts := [op(dts),0];
    fi;
  od;

  # At this point the table with entrix of dixon matrix have been constructed
  # and dcolH contains all monomials in x,... and drowH contains all monomials in x_,...
  # All minors are saved in dts list.

  nRows := nops(drowH);
  nCols := nops(dcolH);

  drowH := convert(drowH,list);
  if (nRows > 1) then
    drowH := convert(sort(convert(drowH,`+`), newVars, plex),list);
  fi;
  dcolH := convert(dcolH,list);
  if (nRows > 1) then
    dcolH := convert(sort(convert(dcolH,`+`), vars, plex),list);
  fi;

  DM := Matrix(nRows, nCols, 0);

  for i from 1 to nRows do
    for j from 1 to nCols do 
      if (assigned(tb[drowH[i],dcolH[j]])) then
        DM[i,j] := tb[drowH[i],dcolH[j]];
      fi;
    od:
  od:

  rowH := drowH;
  colH := dcolH;
  minors := chs;
  minorvals := dts;
  eval(DM);
end:
end module:
