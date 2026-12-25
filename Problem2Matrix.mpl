#----------------------------------------------------
PrintProblemInfo := proc(fileD)
local pol, nPols, idx, degs, bounds;
  fprintf(fileD, "_Problem_Info_['name'] := \"%s\";\n", prb['pname']);
  fprintf(fileD, "_Problem_Info_['desc'] := \"%s\";\n", prb['desc']);
  fprintf(fileD, "_Problem_Info_['variables'] := %a;\n", prb['variables']);    
  fprintf(fileD, "_Problem_Info_['parameters'] := %a;\n", prb['parameters']);
  nPols := nops(prb['polynomials']);
  fprintf(fileD, "# Polynomial system of %d polynomials in %d variables.\n", nPols, nops(prb['variables']));
  fprintf(fileD, "_Problem_Info_['polynomials'] := [\n");
  degs := [];
  for idx from 1 to nPols do
    pol := prb['polynomials'][idx];
   degs := [op(degs), degree(pol, prb['variables'])];
   if (idx < nPols) then
     fprintf(fileD, "  %a, # Total Degree: %d\n", pol, degs[-1]);
   else
     fprintf(fileD, "  %a # Total Degree: %d\n];\n", pol, degs[-1]);
   fi;
  od;
  bounds := [seq(convert(subsop(i=NULL, degs), `*`),i=1..nops(degs))];
  fprintf(fileD, "_Problem_Info_['ProjectiveBounds'] := %a; # Total of %d\n", bounds, convert(bounds, `+`));
end proc:

#----------------------------------------------------------------
PrintMatrixType := proc(fileD, mtype::string)
  fprintf(fileD, "_Problem_Info_['matrixtype'] := \"%s\";\n", mtype);
end:
#----------------------------------------------------
PrintVariables := proc(fileD, varLst)
local nVars, varIdx;
  nVars := nops(varLst);
  fprintf(fileD, "# List of %d variable(s) appearing in the matrix.\n", nVars);
  fprintf(fileD, "Variables := [");
  for varIdx from 1 to nops(varLst) do 
    if (varIdx > 1) then 
      fprintf(fileD, ",'%a'", varLst[varIdx]);
    else
      fprintf(fileD, "'%a'", varLst[varIdx]);
    fi;
  od;
  fprintf(fileD, "];\n");  
end proc;
#-----------------------------------------------------
PrintMatrix := proc(fileD, Mtrx, mtxname::string)
local nRows, nCols, rowIdx, colIdx, notfirst, nVars, varLst, nonZeroCount;
    
    (nRows,nCols) := op(1, Mtrx);
    nVars := nops(prb['parameters']);
    varLst := prb['paramters'];
    
    fprintf(fileD, "\n%s['matrix']:=array(`sparse`, 1..%a,1..%a,[\n", mtxname,nRows, nCols):
    notfirst:=false:
    nonZeroCount := 0;
    for rowIdx from 1 to nRows do
      for colIdx from 1 to nCols do
        if (Mtrx[rowIdx,colIdx] <> 0) then
          nonZeroCount := nonZeroCount + 1;
          if (notfirst) then fprintf(fileD, ",\n"): else notfirst:= true: end if:
          fprintf(fileD,"(%d,%d)=%a",rowIdx,colIdx,convert(factor(Mtrx[rowIdx,colIdx]),horner,varLst)):
        end if:
      end do:
    end do:
    fprintf(fileD, "]\n); # %dx%d matrix is %.3f%% dense\n\n", nRows, nCols, nonZeroCount*100.0/(nRows*nCols)):
end proc:
#-----------------------------------------------------
MatrixDensity := proc(Mtrx)
local nRows, nCols, rowIdx, colIdx, notfirst, nVars, varLst, nonZeroCount;
    
    (nRows,nCols) := op(1, Mtrx);
    
    nonZeroCount := 0;
    for rowIdx from 1 to nRows do
      for colIdx from 1 to nCols do
        if (Mtrx[rowIdx,colIdx] <> 0) then
          nonZeroCount := nonZeroCount + 1;
        end if:
      end do:
    end do:
    nonZeroCount*100.0/(nRows*nCols);
end proc:
#----------------------------------------------------------------
PrintRowHeader := proc(fileD, rowH)
  fprintf(fileD, "_Problem_Info_['mtxRowH'] := %a;\n", rowH);
end proc:
PrintColHeader := proc(fileD, colH)
  fprintf(fileD, "_Problem_Info_['mtxColH'] := %a;\n", colH);
end proc:
#----------------------------------------------------------------
PrintDialyticMatrix := proc(fileD, tm, mtxname::string, mults::list, pols::list, vars::list)
local newpols, i, cfs, t, newpol, j, mtx, rowH, colH, nPols;
 newpols := [];
 nPols := nops(pols);
 for i from 1 to nPols do 
  cfs := [coeffs(expand(pols[i]), vars, 't')];
  t := [t];
  newpol := 0;
  for j from 1 to nops(cfs) do
    fprintf(fileD, "%a := %a;     # Coefficient of %a in pol %d\n", cat('_c',i,'_',j), convert(factor(cfs[j]),horner,vars), t[j], i);
    newpol := newpol + cat('_c',i,'_',j)*t[j];
  od:
  newpols := [op(newpols), newpol];
 od:

 mtx:=timelimit(tm, Dialytic:-ConstructDialyticMatrix(mults,newpols,vars,'rowH','colH'));
 
 PrintRowHeader(fileD, rowH);
 PrintColHeader(fileD, colH);

 PrintMatrix(fileD, mtx, mtxname);
end: