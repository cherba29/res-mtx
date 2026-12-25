
read("lib/Dixon.mpl");
read("lib/Dialytic.mpl");

read("Problem2Matrix.mpl");

# Read in problem definition in variable prb
# and construction parameters
#  ConstructTimeLimit

read("input.mpl");

outputFileName := "output.mpl";

fileD := fopen(outputFileName,`WRITE`):
try
  fprintf(fileD, "_Program_['name'] := \"Problem2DixonMatrix\";\n");
  fprintf(fileD, "_Program_['description'] := \"Creates Dixon Matrix given a polynomial system \";\n");
  fprintf(fileD, "_Program_['version'] := \"0.100\";\n");
  fprintf(fileD, "_Program_['runby'] := \"%s\";\n", kernelopts(version));
  fprintf(fileD, "_Program_['runon'] := \"%s\";\n", kernelopts(system));
  fprintf(fileD, "_Program_['rundate'] := \"%s\";\n", StringTools:-FormatTime("%Y-%m-%d %k:%M:%S"));
  fprintf(fileD, "_Program_['timitlimit'] := \"%.3f\";\n", ConstructTimeLimit);
  fprintf(fileD, "#------------------------------------------\n");
  fprintf(fileD, "# Input file for MatDetIntterp Interpolator.\n\n");
  fprintf(fileD, "# Dixon Matrix for Polynomial System \"%s\"\n", prb['pname']);
  PrintProblemInfo(fileD);
  fprintf(fileD, "# -----------------------------------------\n");
  fprintf(fileD, "\n");
  PrintVariables(fileD, prb['parameters']);
  fprintf(fileD, "\n");
  fprintf(fileD, "\n");
  
  totTime := time();  
  mtx:=timelimit(ConstructTimeLimit, Dixon:-DixonMatrix(prb['polynomials'],prb['variables'],'rowH','colH')):
  totTime := time()-totTime;

  PrintMatrixType(fileD, "Dixon");
  PrintRowHeader(fileD, rowH);
  PrintColHeader(fileD, colH);

  fprintf(fileD, "_Matrix_['totalTime'] := %.3f;\n", totTime);
  fprintf(fileD, "_Matrix_['density'] := %.3f;\n", MatrixDensity(mtx));

  PrintMatrix(fileD, mtx, "Elimination");
    
  fprintf(fileD, "# Interpolate following expression\n");
  fprintf(fileD, "Interpolate:=Det(Elimination);\n");

  fprintf(fileD, "Status := 'SUCCESS';\n");
  fclose(fileD):
catch "time expired":
  fprintf(fileD, "ErrorMsg := \"out of time %q\";\n",lastexception);   
  fprintf(fileD, "Status := 'ERROR';\n");
catch:
  fprintf(fileD, "ErrorMsg := \"Something went wrong: %q\";\n",lastexception):
  fprintf(fileD, "Status := 'ERROR';\n");  
end try:
if (FileTools[IsOpen](fileD)) then 
  fclose(fileD): 
fi;
