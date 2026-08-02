(* t_gpumax.wls — headless smoke test for gpumax.m.
   Run:  wolframscript -file testing/t_gpumax.wls
   CAUTION (Mathematica 11.3 license): close front-end sessions first, or
   wolframscript blocks on an activation prompt. Preflight:
     timeout 20 wolframscript -code 'Print[7*6]'   -> must print 42 *)

script = ExpandFileName[First[$ScriptCommandLine]];
directory = ParentDirectory[DirectoryName[script]] <> "/";
Get["gpumax.m", Path -> directory];

fails = 0;
check[name_, cond_] := (Print[If[TrueQ[cond], "[PASS] ", "[FAIL] "], name];
  If[!TrueQ[cond], fails++]);

check["gpuSelfTest (exact + DE on built-in 4-row problem)",
  gpuSelfTest[] === True];

dataArray = Import[directory <> "examples/m1small.dataArray.csv"];
res = gpuMaximize[dataArray, "exactK2"];
check["m1small exact_k2: bestCount == 1203, certified",
  AssociationQ[res] && res["bestCount"] === 1203 &&
    res["certified"] === True];

algos = gpuAlgorithms[];
check["gpuAlgorithms lists 14 algos + 3 CR methods",
  AssociationQ[algos] && Length[algos["algos"]] === 14 &&
    Length[algos["crMethods"]] === 3];

fullD = directory <> "examples/full25.dataArray.csv";
If[FileExistsQ[fullD],
  fA = Import[fullD];
  gids = Flatten[Import[directory <> "examples/full25.groupIDs.csv"]];
  cr = gpuCR[fA, gids, "cjn", "B" -> 8, "bw" -> 1.0,
    "makePosDef" -> True,
    "pointBeta" -> {3.83345894927859, 2.9240294824446744}];
  check["gpuCR cjn full25: 2x2 finite intervals + estimates matrix",
    AssociationQ[cr] && MatrixQ[cr["cr"]] &&
      Dimensions[cr["cr"]] === {2, 2} && MatrixQ[cr["estimates"]]],
  Print["[SKIP] full25 CSVs not found"]];

Print[If[fails === 0, "ALL TESTS PASSED",
  ToString[fails] <> " FAILED"]];
Exit[If[fails === 0, 0, 1]];
