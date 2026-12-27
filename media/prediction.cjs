// Render the original silent animation with Canvas and FFmpeg. See README.md here.
"use strict";
const {chromium} = require("playwright");
const {spawn,execFileSync} = require("node:child_process");
const {once} = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const dir = path.resolve(__dirname, "..", "docs", "lessons");
const scenes = [
  ["Shift the target", "Treat each word as one example token.", "Each input predicts the next token. The target for “cat” is “sat”."],
  ["Hide the future", "The query at “cat” can read “the” and “cat”.", "Mask the future before softmax so “sat” gets zero attention."],
  ["Turn scores into weights", "Use illustrative scaled scores of 0 and ln 3.", "Exponentiating gives 1 and 3. Divide each by their sum, 4."],
  ["Mix the values", "Follow one channel. Its values are 2 and 6.", "The weighted sum is 5. Later layers turn features into predictions."],
  ["Score the prediction", "Suppose the output head assigns “sat” a probability of 0.25.", "The loss for this target is −ln 0.25, or about 1.386 nats."],
  ["Reuse the prefix", "Cached keys and values let us process only the new token.", "After 32 positions, Forge Mini rebuilds the sliding window."]
];
// This function runs inside an empty browser page. It uses no external media or fonts.
function install() {
  const canvas = document.createElement("canvas");
  canvas.width = 1280;
  canvas.height = 720;
  const c = canvas.getContext("2d",{alpha:false});
  const mint="#66e7cf", ink="#f9f6ed", muted="#acc1d6", lilac="#c6b1ff", gold="#ffad66";
  const smooth=v=>{const x=Math.min(1,Math.max(0,v));return x*x*(3-2*x)};
  const draw=(x,y,w,h,r,color)=>{
    c.beginPath();c.roundRect(x,y,w,h,r);c.fillStyle=color;c.fill();
  };
  const label=(s,x,y,size,color=ink,align="center",weight=600,mono=false)=>{
    c.font=weight+" "+size+"px "+(mono?"Menlo,monospace":"Helvetica Neue,Arial,sans-serif");
    c.fillStyle=color;c.textAlign=align;c.textBaseline="middle";c.fillText(s,x,y);
  };
  const segment=(x,y,a,b,width,color)=>{
    c.beginPath();c.lineWidth=width;c.strokeStyle=color;c.moveTo(x,y);c.lineTo(a,b);c.stroke();
  };
  const token=(word,x,y,color,w=194)=>{
    draw(x-w/2,y-39,w,78,16,color||"#1a3245");
    label(word,x,y,37,color?"#0c1821":ink);
  };
  const tokens=["the","cat","sat","down"];
  window.frame=([id,t,title,caption])=>{
    const bg=c.createLinearGradient(0,0,1240,800);
    bg.addColorStop(0,"#111c2c");bg.addColorStop(.65,"#0b1723");bg.addColorStop(1,"#122b34");
    c.fillStyle=bg;c.fillRect(0,0,1280,720);
    for(let x=31;x<1280;x+=31)for(let y=24;y<720;y+=31)draw(x,y,1.6,1.6,.8,"#274054");
    for(let i=0;i<6;i++){
      draw(64+i*194,35,182,5,2.4,"#344555");
      if(i<=id) draw(64+i*194,35,Math.max(3,182*(i===id?t/8:1)),5,2.4,mint);
    }
    label("TRANSFORMER FORGE   /   ONE PREDICTION",66,88,22,gold,"left",650,true);
    label("0"+(id+1)+"   /   06",1216,88,22,muted,"right",600,true);
    label(title,63,160,62,ink,"left",700);
    const stage=(start,duration=.75)=>smooth((t-start)/duration);
    const fade=(start,func,duration)=>{
      c.save();c.globalAlpha=stage(start,duration);c.translate(0,16*(1-c.globalAlpha));func();c.restore();
    };
    if(id===0){
      label("INPUT",150,297,23,muted,"center",600,true);
      label("TARGET",150,495,23,muted,"center",600,true);
      const x=[405,695,985];
      x.forEach((a,i)=>{
        fade(.18*i,()=>token(tokens[i],a,297,i===1?gold:null));
        const p=stage(1.6+i*.48);
        if(p>0){
          draw(a-2,348,4,84*p,2,mint);
          if(p>.9)label("↓",a,419,43,mint);
        }
        fade(2.1+i*.48,()=>token(tokens[i+1],a,495,i===1?mint:null));
      });
      fade(4,()=>label("predicts",785,394,23,mint,"left",550));
    } else if(id===1){
      label("KEYS",159,287,23,muted,"center",600,true);
      label("QUERY",159,497,23,muted,"center",600,true);
      [405,695,985].forEach((x,i)=>{
        const p=stage(.55+i*.55);
        segment(695,449,695+(x-695)*p,449-119*p,5,i===2?"#485363":mint);
        token(tokens[i],x,287,i===2?null:mint);
      });
      token("cat",695,497,gold);
      fade(2.5,()=>{
        draw(943,363,84,62,15,"#3b2d30");label("×",985,391,51,"#ffbb97");
        label("masked",1088,395,25,gold);
      });
      fade(4,()=>label("0% weight",985,492,28,muted,"center",550,true));
    } else if(id===2){
      ["the","cat","sat"].forEach((word,i)=>{
        const y=271+118*i;
        token(word,178,y,null,180);
        label(["0","ln 3","−∞"][i],393,y,35,i===2?muted:ink,"center",600,true);
        fade(.7+i*.4,()=>label("→",507,y,43,muted));
        fade(1.2+i*.4,()=>label(["1 / 4","3 / 4","0 / 4"][i],630,y,32,ink,"center",550,true));
        draw(762,y-17,310,34,12,"#223a50");
        const pct=[.25,.75,0][i],p=stage(2.4+i*.45,1.25);
        if(p*pct>0)draw(762,y-17,p*pct*310,34,12,i===1?mint:lilac);
        fade(3.6+i*.3,()=>label(Math.round(pct*100)+"%",1155,y,30,pct?ink:muted,"center",600,true));
      });
    } else if(id===3){
      [0,1].forEach(i=>{
        const y=295+181*i;
        token(tokens[i],176,y,i?mint:lilac,178);
        fade(.25+i*.6,()=>label(i?"0.75 × 6":"0.25 × 2",454,y,39,ink,"center",550,true));
        fade(1.65+i*.55,()=>{
          label("=",625,y,38,muted);
          label(i?"4.5":"0.5",733,y,46,i?mint:lilac,"center",600,true);
          segment(820,y,935,386,5,i?mint:lilac);
        });
      });
      fade(3.3,()=>{
        draw(937,308,232,156,26,"#1a4549");
        label("5",1053,365,76,mint);
        label("one feature",1053,442,24,ink);
      });
    } else if(id===4){
      label("EXAMPLE OUTPUT",75,258,23,muted,"left",600,true);
      draw(75,304,1112,88,16,"#293c54");
      draw(75,304,Math.max(1,278*stage(.45,1)),88,16,gold);
      fade(1.45,()=>{
        label("sat   25%",214,349,34,"#0e1721");
        label("Other tokens   75%",765,349,33,ink);
      });
      fade(2.8,()=>label("−ln(0.25)",377,496,48,ink,"center",600,true));
      fade(3.9,()=>label("≈  1.386 nats",824,496,51,mint,"center",600,true));
    } else {
      label("FIRST PASS",70,288,22,muted,"left",600,true);
      label("NEXT PASS",70,474,22,muted,"left",600,true);
      const x=[395,674,953];
      x.forEach((a,i)=>{
        if(i<2){
          token(tokens[i],a,288,null);
          fade(.6+.35*i,()=>{
            segment(a,341,a,417,4,mint);
            draw(a-62,356,124,45,12,"#214649");label("reuse",a,378,23,mint);
          });
        }
        fade(1.75+.4*i,()=>token(tokens[i],a,474,i===2?gold:mint));
      });
      fade(3,()=>label("new",1104,473,27,gold));
      fade(4.3,()=>label("32-token window",982,286,27,muted,"center",550,true));
    }
    draw(54,587,1172,92,18,"#08121e");
    label(caption,640,634,30,ink,"center",500);
    if(c.measureText(caption).width>1125)throw Error("Caption too wide: "+caption);
    return canvas.toDataURL("image/png").slice(22);
  };
}
async function render() {
  fs.mkdirSync(dir,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH || undefined});
  try {
    const page=await browser.newPage();
    await page.evaluate(install);
    const fps=18;
    const shot=async (id,t)=>Buffer.from(await page.evaluate(args=>window.frame(args),
      [id,t,scenes[id][0],scenes[id][t<4?1:2]]),"base64");
    if (process.argv.includes("--preview")) {
      for (let i=0;i<scenes.length;i++) fs.writeFileSync("frame-"+i+".png",await shot(i,6));
      return;
    }
    const ff=spawn("ffmpeg",["-v","error","-y","-f","image2pipe","-c:v","png","-framerate",fps+"","-i","pipe:0",
      "-an","-c:v","libx264","-threads","2","-preset","fast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",
      path.join(dir,"one-prediction.mp4")],{stdio:["pipe","ignore","inherit"]});
    const finished=once(ff,"close");
    const stamp=n=>"00:00:"+String(n).padStart(2,"0")+".000";
    let captions="WEBVTT\n\n";
    try {
      for(let i=0;i<scenes.length;i++) {
        for(let half=0;half<2;half++){
          const start=i*8+half*4;
          captions+=stamp(start)+" --> "+stamp(start+4)+" line:5%\n"+scenes[i][half+1]+"\n\n";
        }
        for(let f=0;f<8*fps;f++){
          const frame=await shot(i,f/fps);
          if(!ff.stdin.write(frame))await once(ff.stdin,"drain");
        }
      }
    } finally {ff.stdin.end();}
    if ((await finished)[0]!==0)throw Error("FFmpeg failed");
    execFileSync("ffmpeg",["-v","error","-y","-ss","6","-i",path.join(dir,"one-prediction.mp4"),
      "-frames:v","1","-q:v","3",path.join(dir,"one-prediction.jpg")]);
    fs.writeFileSync(path.join(dir,"one-prediction.vtt"),captions.trimEnd()+"\n");
  } finally {
    await browser.close();
  }
}
render().catch(err=>{console.error(err);process.exitCode=1;});
