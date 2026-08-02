(* ::Package:: *)

(* gpumax.m — bridge from Mathematica to the Python GPU toolkit (python/msegpu).

   HAND-MAINTAINED FILE. Unlike every other module in this repo there is NO
   .nb pair: edit this file directly. It is loaded opt-in (mse.m does not
   load it):

       directory = "/absolute/path/to/MSE-Mathematica/";   (* same global as mse.m *)
       Get["gpumax.m", Path -> directory]

   Requires the Python venv described in python/README.md.

       gpuMaximize[dataArray, "exact"]                    certified exact (k auto)
       gpuMaximize[dataArray, "de", "gens" -> 600]        any of gpuAlgorithms[]
       gpuMaximize[dataArray, groupIDs, "milp", "timeLimit" -> 60]
       gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12]
       gpuAlgorithms[]    gpuSelfTest[]

   Option names are camelCase here and translated to Python snake_case
   ("ssSize" -> ss_size); ALL-CAPS names ("B", "F", "CR") pass unchanged.
   Results come back as Associations with camelCased keys ("bestCount",
   "bestBeta", "certified", "perMarket", "symmetricCi", ...). Failures
   issue Message[...::pyerr, ...] and return $Failed. *)

gpuMaximize::usage = "gpuMaximize[dataArray, algo, opts___Rule] maximizes the score via the Python GPU toolkit; gpuMaximize[dataArray, groupIDs, algo, opts] adds per-market stats. Algorithms: gpuAlgorithms[].";
gpuCR::usage = "gpuCR[dataArray, groupIDs, method, opts___Rule] computes a confidence region; method: \"subsampling\" | \"smoothed\" | \"cjn\".";
gpuAlgorithms::usage = "gpuAlgorithms[] lists the bridge's algorithms and CR methods.";
gpuSelfTest::usage = "gpuSelfTest[] checks venv + bridge with a tiny problem (certified optimum 3/4).";
gpuPythonExecutable::usage = "Set to a python path string to override auto-detection (python/.venv, then examples/.venv, then python3).";
gpuKeepTempFiles::usage = "Set True to keep the temp CSV/JSON handoff files for debugging.";
gpuBridgeDirectory::usage = "Directory containing the msegpu package (default: directory <> \"python\").";

gpuMaximize::pyerr = "Python bridge failed: `1`";
gpuCR::pyerr = "Python bridge failed: `1`";
gpuAlgorithms::pyerr = "Python bridge failed: `1`";

If[!StringQ[gpuBridgeDirectory],
  gpuBridgeDirectory = FileNameJoin[{directory, "python"}]];
If[!ValueQ[gpuPythonExecutable], gpuPythonExecutable = Automatic];
If[!ValueQ[gpuKeepTempFiles], gpuKeepTempFiles = False];

gpuPython[] := If[StringQ[gpuPythonExecutable], gpuPythonExecutable,
  SelectFirst[
    FileNameJoin[{directory, #}] & /@
      {"python/.venv/bin/python", "examples/.venv/bin/python"},
    FileExistsQ, "python3"]];

(* "ssSize" -> "ss_size"; ALL-CAPS keys ("B","F","CR") pass unchanged *)
gpuToSnake[s_String] := If[UpperCaseQ[s], s,
  ToLowerCase[StringReplace[s, {
    StartOfString ~~ u : RegularExpression["[A-Z]"] :> u,
    u : RegularExpression["[A-Z]"] :> "_" <> u}]]];
gpuToCamel[s_String] :=
  StringReplace[s, "_" ~~ u_ :> ToUpperCase[u]];

gpuTempFile[ext_String] := FileNameJoin[{$TemporaryDirectory,
  "msegpu_" <> ToString[$ProcessID] <> "_" <>
    ToString[RandomInteger[10^9]] <> ext}];

gpuNumericMatrixQ = MatrixQ[#, NumericQ] &;

gpuRun[cmdArgs_List, opts_List, head_Symbol] := Module[
  {outFile = gpuTempFile[".json"], optJson, proc, res, err},
  optJson = ExportString[
    Association[(gpuToSnake[ToString[First[#]]] -> Last[#]) & /@ opts],
    "JSON", "Compact" -> True];
  proc = RunProcess[
    Join[{gpuPython[], "-m", "msegpu.bridge"}, cmdArgs,
      {"--out", outFile, "--options", optJson}],
    ProcessDirectory -> gpuBridgeDirectory];
  res = If[FileExistsQ[outFile], Quiet@Import[outFile, "RawJSON"], $Failed];
  If[!TrueQ[gpuKeepTempFiles], Quiet@DeleteFile[outFile]];
  If[proc["ExitCode"] =!= 0 || !AssociationQ[res] || res["ok"] =!= True,
    err = Which[
      AssociationQ[res] && KeyExistsQ[res, "error"], res["error"],
      StringQ[proc["StandardError"]] && proc["StandardError"] =!= "",
        proc["StandardError"],
      True, "no JSON produced — is the venv set up? (python/README.md)"];
    Message[head::pyerr, err]; Return[$Failed]];
  res];

gpuExportData[dA_] := Module[{f = gpuTempFile[".dataArray.csv"]},
  Export[f, dA, "CSV"]; f];
gpuExportGids[gids_] := Module[{f = gpuTempFile[".groupIDs.csv"]},
  Export[f, List /@ gids, "CSV"]; f];

gpuMaximize[dA_?gpuNumericMatrixQ, algo_String : "exact", opts___Rule] :=
  gpuMaximizeImpl[dA, None, algo, {opts}];
gpuMaximize[dA_?gpuNumericMatrixQ, gids_ /; VectorQ[gids, IntegerQ],
    algo_String : "exact", opts___Rule] :=
  gpuMaximizeImpl[dA, gids, algo, {opts}];

gpuMaximizeImpl[dA_, gids_, algo_, opts_List] := Module[
  {dataF = gpuExportData[dA], gidF = None, args, res},
  args = {"--task", "maximize", "--algo", gpuToSnake[algo],
    "--data", dataF};
  If[gids =!= None, gidF = gpuExportGids[gids];
    args = Join[args, {"--groupids", gidF}]];
  res = gpuRun[args, opts, gpuMaximize];
  If[!TrueQ[gpuKeepTempFiles],
    Quiet[DeleteFile /@ DeleteCases[{dataF, gidF}, None]]];
  If[res === $Failed, $Failed, KeyMap[gpuToCamel, res]]];

gpuCR[dA_?gpuNumericMatrixQ, gids_ /; VectorQ[gids, IntegerQ],
    method_String, opts___Rule] := Module[
  {dataF = gpuExportData[dA], gidF = gpuExportGids[gids], res, est},
  res = gpuRun[{"--task", "cr", "--method", gpuToSnake[method],
      "--data", dataF, "--groupids", gidF}, {opts}, gpuCR];
  If[!TrueQ[gpuKeepTempFiles], Quiet[DeleteFile /@ {dataF, gidF}]];
  If[res === $Failed, Return[$Failed]];
  If[KeyExistsQ[res, "estimates_csv"] && FileExistsQ[res["estimates_csv"]],
    est = Rest@Import[res["estimates_csv"], "CSV"];   (* drop header row *)
    If[!TrueQ[gpuKeepTempFiles], Quiet@DeleteFile[res["estimates_csv"]]];
    res = Append[res, "estimates" -> est]];
  KeyMap[gpuToCamel, res]];

gpuAlgorithms[] := Module[{res = gpuRun[{"--list"}, {}, gpuAlgorithms]},
  If[res === $Failed, $Failed, KeyMap[gpuToCamel, res]]];

(* 4-row k=1 problem; rows satisfied iff a + b*c >= 0; certified max = 3 *)
gpuSelfTest[] := Module[
  {a = {{1., 2.}, {1., -1.}, {-1., 0.5}, {2., 1.}}, r1, r2},
  r1 = gpuMaximize[a, "exact"];
  r2 = gpuMaximize[a, "de", "gens" -> 60, "pop" -> 32];
  Which[
    r1 === $Failed || r2 === $Failed, $Failed,
    r1["bestCount"] === 3 && r2["bestCount"] === 3,
      Print["gpuSelfTest: OK (exact & DE both 3/4; exact beta = ",
        r1["bestBeta"], ")"]; True,
    True,
      Print["gpuSelfTest: MISMATCH exact=", r1["bestCount"],
        " de=", r2["bestCount"]]; False]];
