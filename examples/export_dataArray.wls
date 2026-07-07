#!/usr/bin/env wolframscript
(* ::Package:: *)

(* Export dataArray (+ groupIDs + golden objective samples) to CSV for the Python GPU port.

   usage: wolframscript -file export_dataArray.wls <datafile.dat> <outprefix>

   Produces:
     <outprefix>.dataArray.csv  -- numIneqs x noAttr, full float64 round-trip precision
     <outprefix>.groupIDs.csv   -- market id of each inequality (one per row)
     <outprefix>.golden.csv     -- rows b1,...,bk,count : reference objective values
*)

args = Rest@$ScriptCommandLine;
If[Length[args] < 2,
  Print["usage: export_dataArray.wls <datafile> <outprefix>"]; Exit[1]];
{datafile, outprefix} = args[[1 ;; 2]];

directory = ParentDirectory[DirectoryName[ExpandFileName[First[$ScriptCommandLine]]]] <> "/";
Print["repo directory: ", directory];
If[! FileExistsQ[directory <> "mse.m"],
  Print["FATAL: mse.m not found in ", directory]; Exit[1]];
Get[directory <> "mse.m"];
If[Head[objective] =!= Symbol || DownValues[objective] === {},
  Print["FATAL: mse.m did not load (objective undefined)"]; Exit[1]];

Print["## importing ", datafile];
Print["## import time: ",
  First@AbsoluteTiming[import[datafile, "precomp"];]];
Print["## noM=", noM, "  noAttr=", noAttr, "  noU=", Short[noU, 3]];

Print["## Cineqmembers time: ", First@AbsoluteTiming[Cineqmembers[mate];]];
Print["## CpayoffMatrix time: ",
  First@AbsoluteTiming[CpayoffMatrix[payoffDM];]];
Print["## CdataArray time: ",
  First@AbsoluteTiming[CdataArray[payoffMatrix, Cx[noAttr - 1]];]];
Print["## dataArray dims: ", Dimensions[dataArray]];
If[! Developer`PackedArrayQ[dataArray] ||
   ! NumericQ[Total[Flatten[dataArray]]],
  Print["FATAL: dataArray is not a numeric packed array"]; Exit[1]];
Print["## dataArray checksum (Total): ",
  ToString[Total[Flatten[dataArray]], InputForm]];

Export[outprefix <> ".dataArray.csv", dataArray, "CSV"];
Export[outprefix <> ".groupIDs.csv", Flatten[groupIDs], "CSV"];
Print["## wrote ", outprefix <> ".dataArray.csv"];

(* golden reference: objective counts at fixed random betas + special points *)
SeedRandom[20260707];
k = noAttr - 1;
betas = Join[
   RandomReal[{-10, 10}, {64, k}],
   {ConstantArray[0., k], ConstantArray[1., k]},
   If[k == 2, {{3.85104, 2.93907}}, {}]];
golden = Append[#, objective[dataArray, Sequence @@ #]] & /@ betas;
If[! VectorQ[golden[[All, -1]], IntegerQ],
  Print["FATAL: golden counts are not integers"]; Exit[1]];
Export[outprefix <> ".golden.csv", golden, "CSV"];
Print["## golden: ", Length[golden], " rows, max count = ",
  Max[golden[[All, -1]]], " of ", Length[dataArray]];
Print["## done."];
