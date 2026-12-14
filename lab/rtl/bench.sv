`timescale 1ns/1ps
module bench;
    reg clk=0, reset, start=0;
    reg [10:0] token;
    reg [8:0] expected_context;
    wire ready, done, error;
    wire rom_en, ram_en, ram_write;
    wire [10:0] rom_addr, ram_addr;
    wire [31:0] ram_wdata;
    reg [31:0] rom_rdata, ram_rdata;
    nf_faststate dut(.*);
    always #12.5 clk=~clk;

    reg [31:0] rom[0:1283];
    reg [31:0] ram[0:1471];
    reg [31:0] frame[0:2048];
    integer tick=0, due=-1, issued, last_rom=-10, began=0;
    integer nrom, nreads, nwrites, pairs, group_no, within_group, req_addr;
    integer count=0, candidates=0, stream_start, elapsed;
    integer vectors, frame_no, i, fd, got;
    integer high=0, low=0, longest=0, total=0, wraps=0;
    integer min_spacing=1000;
    reg [15:0] visited=0;
    reg invalid=0;
    reg [31:0] saved;

    // Poison responses outside the stated service edges. Check every ROM
    // address, exact issue edge and final write with no internal RTL taps.
    always @(posedge clk) begin
        tick=tick+1;
        ram_rdata<=32'bx;
        rom_rdata<=32'bx;
        if (reset) begin
            if (ram_en!==0 || rom_en!==0) $fatal(1,"bus activity during reset");
            due=-1;
            count=0;
        end else begin
            if (ready && start) begin
                began=tick;
                nrom=0; nreads=0; nwrites=0; pairs=0;
                if (!invalid) begin
                    count=token==0 ? 0 : count+1;
                    candidates=count>382 ? 382 : count;
                    stream_start=count==0 ? 301 : 307+6*candidates;
                end
            end
            elapsed=tick-began;
            if (elapsed>17920) $fatal(1,"timeout at frame %0d",frame_no);
            if (tick==due-1) rom_rdata<=rom[issued];
            if (rom_en===1'bx || ram_en===1'bx) $fatal(1,"indeterminate request");
            if (rom_en) begin
                if (tick-last_rom<10) $fatal(1,"ROM cooldown violated");
                if (tick-last_rom<min_spacing) min_spacing=tick-last_rom;
                if (nrom<4) begin
                    req_addr=nrom;
                    if (elapsed!=1+11*nrom) $fatal(1,"header issue time");
                end else begin
                    group_no=(nrom-4)/40;
                    within_group=(nrom-4)%40;
                    req_addr=within_group<8 ? 1028+8*group_no+within_group
                                            : 4+32*group_no+within_group-8;
                    if (elapsed!=stream_start+10*(nrom-4)) $fatal(1,"ROM stream issue time");
                end
                if (rom_addr!==req_addr || nrom>=1284)
                    $fatal(1,"expected ROM address %0d, got %0d",req_addr,rom_addr);
                issued=rom_addr;
                last_rom=tick;
                due=tick+10;
                nrom=nrom+1;
            end
            if (ram_en) begin
                if (invalid || ram_addr>1471 || (^ram_addr)===1'bx || ram_write===1'bx)
                    $fatal(1,"invalid SRAM transfer");
                if (ram_write) begin
                    if ((^ram_wdata)===1'bx) $fatal(1,"indeterminate write");
                    if (ram_addr<1024) begin
                        if (ram_addr!==pairs) $fatal(1,"logit write address");
                        if (elapsed!=stream_start+10*(8+40*(pairs/32)+(pairs%32))+18)
                            $fatal(1,"logit write time");
                        if (ram_wdata!==frame[1025+pairs])
                            $fatal(1,"frame %0d pair %0d got %h expected %h",frame_no,pairs,
                                   ram_wdata,frame[1025+pairs]);
                        high=high+(ram_wdata[15:0]==16'h7fff)+(ram_wdata[31:16]==16'h7fff);
                        low=low+(ram_wdata[15:0]==16'h8000)+(ram_wdata[31:16]==16'h8000);
                        pairs=pairs+1;
                    end
                    ram[ram_addr]<=ram_wdata;
                    nwrites=nwrites+1;
                end else begin
                    ram_rdata<=ram[ram_addr];
                    if (ram_addr>=1216 && elapsed>=stream_start && (ram_addr<1472))
                        for (integer j=0;j<8;j=j+1) visited[ram[ram_addr][4*j +: 4]]=1'b1;
                    nreads=nreads+1;
                end
            end
        end
    end

    task automatic launch(input [10:0] id);
        begin
            if (ready!==1) $fatal(1,"not ready");
            token=id; start=1;
            @(negedge clk);
            start=0; token=11'bx;
            if (ready!==0 || done!==0) $fatal(1,"not busy");
        end
    endtask

    initial begin
        reset=1;
        if (!$value$plusargs("n=%d",vectors) || vectors<1) $fatal(1,"specify +n=COUNT");
        $readmemh("rom.hex",rom);
        fd=$fopen("vectors.dat","rb");
        if (!fd) $fatal(1,"vectors.dat missing");
        expected_context=rom[2][24:16];
        repeat(3) @(negedge clk);
        reset=0;
        @(negedge clk);
        // Reject a bad magic value, an unsupported mode, a mismatched
        // window and a wrong fractional width before touching SRAM.
        invalid=1;
        for (i=0;i<4;i=i+1) begin
            saved=rom[i];
            rom[i]=rom[i]^(i==1 ? 32'd2 : 32'h10000);
            launch(11'd7);
            while (done!==1) @(negedge clk);
            if (!error || nrom!=i+1 || elapsed!=11*(i+1)) $fatal(1,"bad header accepted");
            rom[i]=saved;
        end
        invalid=0;
        launch(11'd31);
        repeat(70) @(negedge clk);
        reset=1;
        repeat(2) @(negedge clk);
        reset=0;
        @(negedge clk);
        for (frame_no=0;frame_no<vectors;frame_no=frame_no+1) begin
            got=$fread(frame,fd);
            if (got!=8196 || frame[0]>2047) $fatal(1,"truncated vector");
            for (i=0;i<1024;i=i+1) ram[i]=frame[i+1];
            launch(frame[0][10:0]);
            // A spurious start while busy must not replace the active job.
            if (frame_no==0) begin
                repeat(400) @(negedge clk);
                token=42; start=1;
                @(negedge clk);
                start=0; token=11'bx;
            end
            while (done!==1) @(negedge clk);
            if (error!==0 || ready!==1 || elapsed!=stream_start+12808)
                $fatal(1,"timing/response error frame %0d, elapsed %0d",frame_no,elapsed);
            if (nrom!=1284 || pairs!=1024 ||
                nreads!=2048+(count>384 ? 384 : count)+(count>0)+candidates ||
                nwrites!=1280+(count>0)+candidates) $fatal(1,"traffic count mismatch");
            if (elapsed>longest) longest=elapsed;
            if (count>384) wraps=wraps+1;
            total=total+elapsed;
            if ((frame_no%100)==99) $display("checked %0d inputs",frame_no+1);
        end
        $fclose(fd);
        $display("PASS inputs=%0d logits=%0d clocks=%0d max=%0d spacing=%0d wraps=%0d high=%0d low=%0d codes=%h",
                 vectors,2048*vectors,total,longest,min_spacing,wraps,high,low,visited);
        $finish;
    end
endmodule
